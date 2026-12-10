// SPDX-License-Identifier: MIT
//! A full touchscreen FIFO can shed old motion, but must leave the guest with the slot and key state on which
//! the remaining reports depend. Keep the state of events actually delivered, including a partially sent report.
use super::*;
use crate::input::ev::{BTN_TOUCH, KEY_HOMEPAGE, KEY_MUTE};
use crate::input::SLOTS;

const AXES: [u16; 4] = [ABS_MT_POSITION_X, ABS_MT_POSITION_Y, ABS_MT_PRESSURE, ABS_MT_TOUCH_MAJOR];
const KEYS: [u16; 6] = [BTN_TOUCH, KEY_POWER, KEY_VOLUMEDOWN, KEY_VOLUMEUP, KEY_HOMEPAGE, KEY_MUTE];

#[derive(Clone, Copy, PartialEq, Eq)]
struct Slot {
    id: i32,
    axes: [i32; AXES.len()],
}

#[derive(Clone)]
pub(super) struct TouchState {
    selected: i32,
    slots: [Slot; SLOTS],
    keys: [bool; KEYS.len()],
}

impl Default for TouchState {
    fn default() -> Self {
        Self { selected: 0, slots: [Slot { id: -1, axes: [0; AXES.len()] }; SLOTS], keys: [false; KEYS.len()] }
    }
}

impl TouchState {
    pub(super) fn apply(&mut self, ev: Event) {
        match ev.kind {
            EV_ABS if ev.code == ABS_MT_SLOT => self.selected = ev.value,
            EV_ABS => {
                if let Some(slot) = self.slots.get_mut(self.selected as usize) {
                    if ev.code == ABS_MT_TRACKING_ID {
                        slot.id = ev.value;
                    } else if let Some(index) = AXES.iter().position(|&axis| axis == ev.code) {
                        slot.axes[index] = ev.value;
                    }
                }
            }
            EV_KEY => {
                if let Some(index) = KEYS.iter().position(|&key| key == ev.code) {
                    self.keys[index] = ev.value != 0;
                }
            }
            _ => {}
        }
    }

    fn transition(&self, next: &Self, complete: bool) -> Vec<Event> {
        let mut events = Vec::new();
        let mut emit = |kind, code, value| events.push(Event { kind, code, value });
        let mut lifted = false;
        for (i, (old, new)) in self.slots.iter().zip(&next.slots).enumerate() {
            if old.id >= 0 && old.id != new.id {
                emit(EV_ABS, ABS_MT_SLOT, i as i32);
                emit(EV_ABS, ABS_MT_TRACKING_ID, -1);
                lifted = true;
            }
        }
        if lifted && complete {
            let still_down = self.slots.iter().zip(&next.slots).any(|(a, b)| a.id >= 0 && a.id == b.id);
            emit(EV_KEY, BTN_TOUCH, i32::from(still_down));
            emit(EV_SYN, SYN_REPORT, 0);
        }
        for (i, (old, new)) in self.slots.iter().zip(&next.slots).enumerate() {
            if old == new {
                continue;
            }
            emit(EV_ABS, ABS_MT_SLOT, i as i32);
            if new.id >= 0 && old.id != new.id {
                emit(EV_ABS, ABS_MT_TRACKING_ID, new.id);
            }
            for (axis, code) in AXES.into_iter().enumerate() {
                if old.axes[axis] != new.axes[axis] {
                    emit(EV_ABS, code, new.axes[axis]);
                }
            }
        }
        emit(EV_ABS, ABS_MT_SLOT, next.selected);
        for (i, key) in KEYS.into_iter().enumerate() {
            if self.keys[i] != next.keys[i] || (key == BTN_TOUCH && lifted && complete) {
                emit(EV_KEY, key, i32::from(next.keys[i]));
            }
        }
        if complete {
            emit(EV_SYN, SYN_REPORT, 0);
        }
        events
    }
}

impl State {
    pub(super) fn compact_touch_prefix(&mut self) {
        // Prefer a complete report. A single oversized report can fill the FIFO before its first SYN;
        // keep its compacted prefix unterminated so it is published with the real end of the report.
        let cut = (BACKLOG / 2..self.count).find(|&i| report_end(self.queued(i))).map_or(self.count, |i| i + 1);
        let complete = report_end(self.queued(cut - 1));
        let before = self.delivered_touch.as_ref().unwrap();
        let mut next = before.clone();
        let mut unchanged_from = 0;
        let mut base = before.clone();
        let mut repair = Vec::new();
        let mut first = 0;
        while first < cut {
            let end = (first..cut).find(|&i| report_end(self.queued(i))).map_or(cut, |i| i + 1);
            let has_key = (first..end).any(|i| {
                let ev = self.queued(i);
                ev.kind == EV_KEY && ev.code != BTN_TOUCH
            });
            if has_key && unchanged_from < first {
                repair.extend(base.transition(&next, true));
            }
            for i in first..end {
                let ev = self.queued(i);
                next.apply(ev);
                if has_key {
                    repair.push(ev);
                }
            }
            if has_key {
                base = next.clone();
                unchanged_from = end;
            }
            first = end;
        }
        if unchanged_from < cut {
            repair.extend(base.transition(&next, complete));
        }
        // Preserve side-key reports in FIFO order across discarded touch samples. If key traffic alone
        // fills the ring, a bounded device can still restore every key to its physical state.
        if repair.len() >= cut {
            repair = before.transition(&next, complete);
        }
        // At most eight events per slot plus the keys and two SYNs. The newer queued suffix stays in place.
        let removed = cut - repair.len();
        self.head = (self.head + removed) % BACKLOG;
        self.count -= removed;
        for (i, ev) in repair.into_iter().enumerate() {
            self.set_queued(i, ev);
        }
        self.first_motion_end = self.first_motion_end.saturating_sub(removed);
        self.lost += removed as u64;
    }
}
