//! Server-Sent Events (`/events`) supporting in-process broadcast fan-out
//! (with lag-triggered `event: resync`) and cross-process SQLite `PRAGMA data_version` polling.

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::time::Duration;

use axum::extract::{Query, State};
use axum::response::sse::{Event, KeepAlive, Sse};
use serde::Deserialize;
use serde_json::json;
use tokio::sync::mpsc;
use tokio_stream::wrappers::errors::BroadcastStreamRecvError;
use tokio_stream::wrappers::{BroadcastStream, ReceiverStream};
use tokio_stream::{Stream, StreamExt};

use crate::state::{UiSseEvent, UiState};

/// Optional query filter for `GET /events`.
#[derive(Debug, Default, Deserialize)]
pub struct EventsQuery {
    pub run_id: Option<String>,
}

/// Axum handler serving `GET /events` SSE stream.
pub async fn events_handler(
    State(state): State<UiState>,
    Query(query): Query<EventsQuery>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let run_filter = query.run_id;
    let mode = if state.event_tx.is_some() {
        "broadcast"
    } else {
        "poll"
    };
    let connected = Event::default()
        .event("connected")
        .data(json!({ "mode": mode, "run_id": run_filter }).to_string());
    let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(128);

    if let Some(btx) = state.event_tx.clone() {
        let mut bstream = BroadcastStream::new(btx.subscribe());
        tokio::spawn(async move {
            while let Some(item) = bstream.next().await {
                let evt = match item {
                    Ok(ev) => {
                        if let Some(ref w) = run_filter
                            && let Some(ref a) = ev.run_id
                            && a != w
                        {
                            continue;
                        }
                        ui_event_to_sse(ev)
                    }
                    Err(BroadcastStreamRecvError::Lagged(skipped)) => {
                        Event::default().event("resync").data(
                            json!({ "reason": "lagged", "skipped": skipped, "run_id": run_filter })
                                .to_string(),
                        )
                    }
                };
                if tx.send(Ok(evt)).await.is_err() {
                    break;
                }
            }
        });
    } else {
        // Snapshot data_version before emitting `connected` so writes after connect cannot race baseline capture.
        let mut prev: BTreeMap<String, i64> = state
            .data_source
            .poll_data_versions()
            .await
            .unwrap_or_default();
        let (data_source, poll_interval) = (state.data_source.clone(), state.poll_interval);
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(poll_interval);
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            tick.tick().await;
            loop {
                tick.tick().await;
                if tx.is_closed() {
                    break;
                }
                let Ok(curr) = data_source.poll_data_versions().await else {
                    continue;
                };
                let changed: Vec<String> = curr
                    .iter()
                    .filter(|&(k, &v)| prev.get(k) != Some(&v))
                    .map(|(k, _)| k.clone())
                    .collect();
                let removed = prev.keys().any(|k| !curr.contains_key(k));
                if !changed.is_empty() || removed {
                    let data = json!({ "kind": "data_version", "run_id": run_filter, "changed_dbs": changed, "versions": curr });
                    prev = curr;
                    if tx
                        .send(Ok(Event::default().event("update").data(data.to_string())))
                        .await
                        .is_err()
                    {
                        break;
                    }
                }
            }
        });
    }

    let stream =
        tokio_stream::once(Ok::<Event, Infallible>(connected)).chain(ReceiverStream::new(rx));
    Sse::new(stream).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(15))
            .text("keepalive"),
    )
}

fn ui_event_to_sse(ev: UiSseEvent) -> Event {
    let mut sse = Event::default().event(ev.event);
    if let Some(seq) = ev.seq {
        sse = sse.id(seq.to_string());
    }
    sse.data(ev.data.to_string())
}
