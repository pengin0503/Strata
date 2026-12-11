// SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
//
// Wave 15a behavioral verification (host-only, ASan/UBSan clean):
// Models the event-guarded zero-sync want_next==false state machines for
// MixRuntime::step / verify_step and MixMtpDrafter::step, verifying:
//   1. Zero hipStreamSynchronize calls during want_next==false (default).
//   2. Pinned H2D staging buffers are never overwritten before ev_*_h2d sync.
//   3. hipEventRecord occurs strictly before any hipStreamBeginCapture.
//   4. Destructor drains stream if an async want_next==false step is still inflight.
//   5. Kill-switches (eager_step_sync / nohead_force_sync) restore legacy sync behavior.

#include <cassert>
#include <cstdio>
#include <vector>

namespace {

enum class Op {
    WritePinned,
    H2DAsync,
    EventRecord,
    EventSync,
    BeginCapture,
    EndCapture,
    KernelEnqueue,
    StreamSync,
    FreeArena,
};

struct MockRuntime {
    bool has_event = true;
    bool eager_step_sync = false;
    bool step_h2d_inflight = false;
    bool pinned_busy_on_gpu = false;
    int stream_sync_count = 0;
    int event_sync_count = 0;
    int event_record_count = 0;
    std::vector<Op> trace;

    int step(bool want_next) {
        if (step_h2d_inflight) {
            trace.push_back(Op::EventSync);
            ++event_sync_count;
            pinned_busy_on_gpu = false;
            step_h2d_inflight = false;
        }
        // Host writes h_embed_pinned / h_ple_pinned
        assert(!pinned_busy_on_gpu && "Race: pinned host buffer overwritten while H2D inflight!");
        trace.push_back(Op::WritePinned);
        // Async H2D
        trace.push_back(Op::H2DAsync);
        pinned_busy_on_gpu = true;

        if (!want_next && !eager_step_sync && has_event) {
            trace.push_back(Op::EventRecord);
            ++event_record_count;
            step_h2d_inflight = true;
        }

        trace.push_back(Op::KernelEnqueue);
        if (!want_next) {
            if (eager_step_sync || !has_event) {
                trace.push_back(Op::StreamSync);
                ++stream_sync_count;
                pinned_busy_on_gpu = false;
            }
            return -1;
        }
        trace.push_back(Op::StreamSync);
        ++stream_sync_count;
        pinned_busy_on_gpu = false;
        return 42;
    }

    void verify_step() {
        if (step_h2d_inflight) {
            trace.push_back(Op::EventSync);
            ++event_sync_count;
            pinned_busy_on_gpu = false;
            step_h2d_inflight = false;
        }
        assert(!pinned_busy_on_gpu && "Race: verify_step overwrote pinned buffer while H2D inflight!");
        trace.push_back(Op::WritePinned);
        trace.push_back(Op::H2DAsync);
        pinned_busy_on_gpu = true;
        trace.push_back(Op::KernelEnqueue);
        trace.push_back(Op::StreamSync);
        ++stream_sync_count;
        pinned_busy_on_gpu = false;
    }

    void destroy() {
        if (step_h2d_inflight) {
            trace.push_back(Op::StreamSync);
            ++stream_sync_count;
            pinned_busy_on_gpu = false;
            step_h2d_inflight = false;
        }
        assert(!pinned_busy_on_gpu && "Race: freeing arena while stream work inflight!");
        trace.push_back(Op::FreeArena);
    }
};

struct MockMtpDrafter {
    bool has_event = true;
    bool nohead_force_sync = false;
    bool emb_h2d_inflight = false;
    bool pinned_busy_on_gpu = false;
    bool in_capture = false;
    int stream_sync_count = 0;
    int event_sync_count = 0;
    int event_record_count = 0;
    std::vector<Op> trace;

    int step(bool want_next, bool capture_graph) {
        if (emb_h2d_inflight) {
            trace.push_back(Op::EventSync);
            ++event_sync_count;
            pinned_busy_on_gpu = false;
            emb_h2d_inflight = false;
        }
        assert(!pinned_busy_on_gpu && "Race: MTP h_embed_pinned overwritten while H2D inflight!");
        trace.push_back(Op::WritePinned);
        trace.push_back(Op::H2DAsync);
        pinned_busy_on_gpu = true;

        if (!want_next && !nohead_force_sync && has_event) {
            assert(!in_capture && "hipEventRecord must occur strictly outside HIP graph capture!");
            trace.push_back(Op::EventRecord);
            ++event_record_count;
            emb_h2d_inflight = true;
        }

        if (capture_graph) {
            in_capture = true;
            trace.push_back(Op::BeginCapture);
            trace.push_back(Op::KernelEnqueue);
            trace.push_back(Op::EndCapture);
            in_capture = false;
        } else {
            trace.push_back(Op::KernelEnqueue);
        }

        if (!want_next) {
            if (nohead_force_sync || !has_event) {
                trace.push_back(Op::StreamSync);
                ++stream_sync_count;
                pinned_busy_on_gpu = false;
            }
            return -1;
        }
        trace.push_back(Op::StreamSync);
        ++stream_sync_count;
        pinned_busy_on_gpu = false;
        return 7;
    }

    void destroy() {
        if (emb_h2d_inflight) {
            trace.push_back(Op::StreamSync);
            ++stream_sync_count;
            pinned_busy_on_gpu = false;
            emb_h2d_inflight = false;
        }
        assert(!pinned_busy_on_gpu && "Race: freeing MTP arena while stream work inflight!");
        trace.push_back(Op::FreeArena);
    }
};

void test_runtime_eager_prefill_zero_stream_sync() {
    MockRuntime rt;
    // 16 eager prefill tokens: 15 with want_next=false, 1 final with want_next=true
    for (int i = 0; i < 15; ++i) {
        int tok = rt.step(false);
        assert(tok == -1);
    }
    assert(rt.stream_sync_count == 0);
    assert(rt.event_record_count == 15);
    assert(rt.event_sync_count == 14);
    assert(rt.step_h2d_inflight == true);

    // Final token syncs event first, then syncs stream once
    int last = rt.step(true);
    assert(last == 42);
    assert(rt.stream_sync_count == 1);
    assert(rt.event_sync_count == 15);
    assert(rt.step_h2d_inflight == false);
    rt.destroy();
    assert(rt.stream_sync_count == 1);  // no extra drain needed
}

void test_runtime_verify_step_handoff_and_teardown() {
    MockRuntime rt;
    assert(rt.step(false) == -1);
    assert(rt.step_h2d_inflight == true);
    rt.verify_step();
    assert(rt.step_h2d_inflight == false);
    assert(rt.event_sync_count == 1);
    assert(rt.stream_sync_count == 1);

    // Early teardown with inflight async step must drain stream
    assert(rt.step(false) == -1);
    assert(rt.step_h2d_inflight == true);
    rt.destroy();
    assert(rt.stream_sync_count == 2);
}

void test_runtime_kill_switch() {
    MockRuntime rt;
    rt.eager_step_sync = true;
    for (int i = 0; i < 4; ++i) {
        assert(rt.step(false) == -1);
    }
    assert(rt.stream_sync_count == 4);
    assert(rt.event_record_count == 0);
    assert(rt.event_sync_count == 0);
    assert(rt.step_h2d_inflight == false);
    rt.destroy();
}

void test_mtp_autosam_and_graph_capture() {
    MockMtpDrafter mtp;
    // Simulate 5 AutoSAM / SuffixV3 override rounds (want_next=false), with graph capture on round 2
    for (int r = 0; r < 5; ++r) {
        int tok = mtp.step(/*want_next=*/false, /*capture_graph=*/(r == 1));
        assert(tok == -1);
    }
    assert(mtp.stream_sync_count == 0);
    assert(mtp.event_record_count == 5);
    assert(mtp.event_sync_count == 4);
    assert(mtp.emb_h2d_inflight == true);

    // Next normal MTP draft round (want_next=true) waits for ev_emb_h2d then syncs stream once
    assert(mtp.step(/*want_next=*/true, /*capture_graph=*/false) == 7);
    assert(mtp.stream_sync_count == 1);
    assert(mtp.event_sync_count == 5);
    assert(mtp.emb_h2d_inflight == false);

    // Early teardown with inflight want_next=false drains stream safely
    assert(mtp.step(/*want_next=*/false, /*capture_graph=*/false) == -1);
    mtp.destroy();
    assert(mtp.stream_sync_count == 2);
}

void test_mtp_kill_switch() {
    MockMtpDrafter mtp;
    mtp.nohead_force_sync = true;
    for (int r = 0; r < 3; ++r) {
        assert(mtp.step(false, false) == -1);
    }
    assert(mtp.stream_sync_count == 3);
    assert(mtp.event_record_count == 0);
    assert(mtp.event_sync_count == 0);
    mtp.destroy();
}

}  // namespace

int main() {
    test_runtime_eager_prefill_zero_stream_sync();
    test_runtime_verify_step_handoff_and_teardown();
    test_runtime_kill_switch();
    test_mtp_autosam_and_graph_capture();
    test_mtp_kill_switch();
    std::puts("Wave 15a behavioral state-machine tests: ALL PASS");
    return 0;
}
