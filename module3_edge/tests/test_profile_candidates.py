# tests/test_profile_candidates.py
# Module 3 – candidate profiler (EXP-12 run 3 design): the liveness /
# peak-memory model on hand-made op sequences, the stem override, and the
# current pico-A's peak at 224 against a hand calculation.

from __future__ import annotations

from edge_training import profile_candidates as pc
from edge_training.profile_candidates import OpRecord, peak_memory


def test_peak_chain_frees_dead_buffers():
    # in(100) -conv-> a(50) -conv-> b(20); a dies after op 1, in dies after op 0
    ops = [OpRecord("convolution", [1, 900], [2]), OpRecord("convolution", [2, 901], [3])]
    sizes = {1: 100, 2: 50, 3: 20, 900: 7, 901: 7}
    r = peak_memory(ops, sizes, param_keys={900, 901}, input_key=1, output_keys=[3])
    assert r["peak_act_int8_bytes"] == 150          # op 0: in + a (weights not counted)
    assert r["largest_op_int8_bytes"] == 150


def test_peak_keeps_skip_connection_alive():
    # in(10) -> a(40); a -> b(30); b -> c(30); cat(a, c) -> d(70)
    ops = [OpRecord("convolution", [1], [2]), OpRecord("convolution", [2], [3]),
           OpRecord("convolution", [3], [4]), OpRecord("cat", [2, 4], [5])]
    sizes = {1: 10, 2: 40, 3: 30, 4: 30, 5: 70}
    r = peak_memory(ops, sizes, param_keys=set(), input_key=1, output_keys=[5])
    assert r["peak_act_int8_bytes"] == 140          # op 3: a + c + d
    assert r["peak_at_op"] == "3:cat"


def test_unary_activation_shares_buffer_of_dying_input():
    # conv -> x(50); silu(x) -> y(50); x not used again → fused, no extra 50
    ops = [OpRecord("convolution", [1], [2]), OpRecord("silu", [2], [3]), OpRecord("convolution", [3], [4])]
    sizes = {1: 10, 2: 50, 3: 50, 4: 5}
    r = peak_memory(ops, sizes, param_keys=set(), input_key=1, output_keys=[4])
    assert r["peak_act_int8_bytes"] == 60           # op 0: in + x; never x + y


def test_unary_activation_not_fused_when_input_is_reused():
    ops = [OpRecord("convolution", [1], [2]), OpRecord("silu", [2], [3]), OpRecord("add", [2, 3], [4])]
    sizes = {1: 10, 2: 50, 3: 50, 4: 50}
    r = peak_memory(ops, sizes, param_keys=set(), input_key=1, output_keys=[4])
    assert r["peak_act_int8_bytes"] == 150          # op 2: x + y + out


def test_stem_override_sets_first_layer_channels(no_network):
    cfg = pc.candidate_cfg(0.33, 0.1875, 512, 8)
    m = pc.build(cfg)
    assert m.model[0].conv.out_channels == 8
    m2 = pc.build(pc.candidate_cfg(0.33, 0.1875, 512, None))
    assert m2.model[0].conv.out_channels == 16      # make_divisible(64 × 0.1875 = 12, 8)


def test_current_pico_peak_at_224_matches_hand_calculation(no_network):
    r = pc.profile(pc.candidate_cfg(0.33, 0.125, 512, None), (224, 224))
    # input 3×224×224 + first conv output 8×112×112, 1 byte each
    assert r["peak_act_int8_bytes"] == 3 * 224 * 224 + 8 * 112 * 112
    assert r["params_train"] == 414_228             # EXP-12 (train_pico check)
    assert r["params_deploy"] < r["params_train"]   # one-to-many head removed by fuse()
