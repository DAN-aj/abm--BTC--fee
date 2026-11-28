# -*- coding: utf-8 -*-
"""
test_sim.py - Unit test (unittest, chạy được bằng `pytest` hoặc `python -m unittest`).
Kiểm chứng: công thức tài liệu, Mempool, RBF, chọn khối của Miner, bất biến của mô phỏng, H1-H3.
"""
import dataclasses
import json
import math
import unittest

import numpy as np
import pandas as pd

import simulation as sim
from simulation import (BitcoinSimulator, Mempool, MinerAgent, SimConfig, UserAgent, greedy_select,
                        group_metrics, initial_total_fee, rbf_next_fee, run_metrics, run_simulation)


def make_batch(ids, size, fee, budget, strategy=0, deadline=2, submit_min=0, submit_blocks=0):
    n = len(ids)
    full = lambda v, dt: np.full(n, v, dtype=dt) if np.isscalar(v) else np.asarray(v, dtype=dt)
    return dict(
        id=np.asarray(ids, dtype=np.int64), urgency=full(3, np.int8), size_group=full(0, np.int8),
        fee_group=full(0, np.int8), strategy=full(strategy, np.int8), size=full(size, np.int32),
        budget=full(budget, np.int64), deadline=full(deadline, np.int32),
        submit_min=full(submit_min, np.int32), submit_blocks=full(submit_blocks, np.int32),
        initial_fee=full(fee, np.int64), fee=full(fee, np.int64), rbf_count=np.zeros(n, dtype=np.int32))


def small_cfg(**kw):
    base = dict(ticks=240, block_capacity_vb=100_000, seed=7)
    base.update(kw)
    return SimConfig(**base)


class TestFormulas(unittest.TestCase):
    def test_block_probability(self):
        self.assertAlmostEqual(sim.P_BLOCK_PER_MIN, 0.09516, places=5)
        self.assertAlmostEqual(sim.block_probability(0.1, 1.0), 1 - math.exp(-0.1))

    def test_lambda_tx(self):
        # ρ=1, λ_b=0,1, C=1.000.000, E[v]=200  ->  500 giao dịch/phút
        self.assertAlmostEqual(sim.tx_arrival_rate(1.0, 0.1, 1_000_000, 200), 500.0)
        self.assertAlmostEqual(SimConfig(load_rho=1.5).lambda_tx(), 750.0)
        # Thí nghiệm 3B: E[v] = 0,5*150 + 0,5*400 = 275
        c = SimConfig(tx_sizes=(150, 400))
        self.assertAlmostEqual(c.mean_size(), 275.0)
        self.assertAlmostEqual(c.lambda_tx(), 1.5 * 0.1 * 1_000_000 / 275)

    def test_lambda_with_block_schedule(self):
        sched = tuple([1 if t % 20 == 0 else 0 for t in range(100)])       # 5 khối / 100 phút
        c = SimConfig(ticks=100, block_schedule=sched, load_rho=1.0)
        self.assertAlmostEqual(c.observed_block_rate(), 0.05)
        self.assertAlmostEqual(c.lambda_tx(), 0.05 * 1_000_000 / 200)

    def test_initial_fee(self):
        self.assertEqual(initial_total_fee(200, 10, 8000), 2000)
        self.assertEqual(initial_total_fee(200, 10, 1500), 1500)           # bị chặn bởi ngân sách
        self.assertEqual(initial_total_fee(150, 2.5, 10_000), 375)
        self.assertEqual(initial_total_fee(3, 1.1, 10_000), 4)             # ceil(3,3)
        self.assertEqual(initial_total_fee(2000, 1.1, 10 ** 9), 2200)      # chống sai số float

    def test_rbf_next_fee_sequence(self):
        f = 2000
        seq = []
        for _ in range(4):
            f = rbf_next_fee(f, 8000, 1.25)
            seq.append(f)
        self.assertEqual(seq, [2500, 3125, 3907, 4884])                    # ceil(3906,25)=3907; ceil(4883,75)=4884

    def test_rbf_next_fee_capped(self):
        self.assertEqual(rbf_next_fee(7000, 8000, 1.25), 8000)
        self.assertEqual(rbf_next_fee(8000, 8000, 1.25), 8000)

    def test_feerate_cap_h3b(self):
        self.assertAlmostEqual(float(sim.feerate_cap(6000, 150)), 40.0)
        self.assertAlmostEqual(float(sim.feerate_cap(6000, 400)), 15.0)

    def test_mts(self):
        self.assertAlmostEqual(sim.mts(60.0, 10.0, 2.0, 30.0), 50.0 / 28.0)

    def test_config_roundtrip_json(self):
        c = SimConfig(tx_sizes=(150, 400), initial_feerates=(2.0, 10.0, 30.0), rbf_ratio=0.3)
        d = json.loads(c.to_json())
        c2 = SimConfig.from_dict(d)
        self.assertEqual(c, c2)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            SimConfig(rbf_ratio=1.5).validate()
        with self.assertRaises(ValueError):
            SimConfig(load_rho=0).validate()
        with self.assertRaises(ValueError):
            SimConfig(block_capacity_vb=100, tx_sizes=(200,)).validate()


class TestUserAgent(unittest.TestCase):
    def mk(self, **kw):
        a = UserAgent.create(1, 200, 10.0, 8000, strategy="RBF", deadline_blocks=2, **kw)
        a.submit(0, 0)
        return a

    def test_derived(self):
        a = self.mk()
        self.assertEqual(a.fee_total, 2000)
        self.assertAlmostEqual(a.fee_rate, 10.0)
        self.assertAlmostEqual(a.fee_cap, 40.0)

    def test_expired_rule(self):
        a = self.mk()
        self.assertFalse(a.is_expired(2))        # N_waited = 2 = d: chưa quá hạn
        self.assertTrue(a.is_expired(3))         # N_waited = 3 > d

    def test_rbf_three_conditions(self):
        a = self.mk()
        self.assertFalse(a.rbf_eligible(0, False))     # ĐK1 sai: chưa chờ đủ d/2 = 1 khối
        self.assertTrue(a.rbf_eligible(1, False))      # đủ 3 điều kiện
        self.assertFalse(a.rbf_eligible(1, True))      # ĐK2 sai: nằm trong tập dự kiến
        a.fee_total = a.budget
        self.assertFalse(a.rbf_eligible(1, False))     # ĐK3 sai: F = B
        s = UserAgent.create(2, 200, 10.0, 8000, strategy="STATIC")
        s.submit(0, 0)
        self.assertFalse(s.rbf_eligible(5, False))     # STATIC không bao giờ tăng phí

    def test_try_bump(self):
        a = self.mk()
        self.assertTrue(a.try_bump(1, False))
        self.assertEqual((a.fee_total, a.rbf_count), (2500, 1))
        a.fee_total = 7900
        self.assertTrue(a.try_bump(1, False))
        self.assertEqual(a.fee_total, 8000)            # chặn bởi ngân sách
        self.assertFalse(a.try_bump(1, False))

    def test_confirm_on_time(self):
        a = self.mk()
        a.confirm(35, 2)
        self.assertTrue(a.confirmed_on_time())         # N = 2 <= d = 2
        b = self.mk()
        b.confirm(35, 3)
        self.assertFalse(b.confirmed_on_time())


class TestGreedySelect(unittest.TestCase):
    def test_priority_by_feerate(self):
        fr = np.array([1.0, 5.0, 3.0, 4.0])
        sz = np.array([100, 100, 100, 100])
        sel = greedy_select(fr, sz, 250)
        self.assertEqual(list(sel), [1, 3])

    def test_tie_break_by_first_seen_then_id(self):
        fr = np.array([5.0, 5.0, 5.0, 5.0])
        sz = np.array([100] * 4)
        sel = greedy_select(fr, sz, 200, submit_min=np.array([3, 1, 1, 2]), ids=np.array([10, 7, 5, 1]))
        self.assertEqual(list(sel), [2, 1])             # (mốc 1, mã 5) rồi (mốc 1, mã 7)
        sel2 = greedy_select(fr, sz, 200)               # mặc định: thứ tự mảng
        self.assertEqual(list(sel2), [0, 1])

    def test_skip_and_continue(self):
        # Giao dịch 400 vB không vừa chỗ còn lại -> bỏ qua, các giao dịch nhỏ sau đó vẫn được xét
        fr = np.array([10.0, 9.0, 8.0, 7.0])
        sz = np.array([700, 400, 200, 100])
        sel = greedy_select(fr, sz, 1000)
        self.assertEqual(sorted(sel), [0, 2, 3])
        self.assertLessEqual(int(sz[sel].sum()), 1000)

    def test_capacity_never_exceeded_and_matches_bruteforce(self):
        rng = np.random.default_rng(1)
        for _ in range(30):
            n = int(rng.integers(50, 400))
            fr = rng.integers(1, 15, n).astype(float)
            sz = rng.choice([150, 200, 400], n).astype(np.int64)
            cap = 5000
            fast = greedy_select(fr, sz, cap)
            # Tham chiếu: duyệt tuần tự đơn giản
            order = np.argsort(-fr, kind="stable")
            rem, ref = cap, []
            for i in order:
                if sz[i] <= rem:
                    ref.append(int(i))
                    rem -= int(sz[i])
            self.assertEqual(sorted(fast.tolist()), sorted(ref))
            self.assertLessEqual(int(sz[fast].sum()), cap)

    def test_fast_path_equals_full_sort_large(self):
        rng = np.random.default_rng(2)
        n = 20_000
        fr = rng.integers(1, 6, n).astype(float)           # rất nhiều hòa phí
        sz = rng.choice([150, 400], n).astype(np.int64)
        cap = 100_000
        fast = greedy_select(fr, sz, cap)
        order = np.argsort(-fr, kind="stable")
        rem, ref = cap, []
        for i in order:
            if sz[i] <= rem:
                ref.append(int(i))
                rem -= int(sz[i])
            if rem < 150:
                break
        self.assertEqual(sorted(fast.tolist()), sorted(ref))

    def test_all_fit_and_empty(self):
        self.assertEqual(greedy_select(np.empty(0), np.empty(0, dtype=int), 1000).size, 0)
        sel = greedy_select(np.array([2.0, 3.0]), np.array([100, 100]), 1000)
        self.assertEqual(list(sel), [1, 0])


class TestMempoolAndMiner(unittest.TestCase):
    def test_add_and_totals(self):
        mp = Mempool(16)
        mp.add(make_batch(range(10), 200, 2000, 8000))
        mp.add(make_batch(range(10, 40), 300, 3000, 8000))        # buộc mở rộng bộ nhớ
        self.assertEqual(len(mp), 40)
        self.assertEqual(mp.total_vb, 10 * 200 + 30 * 300)
        self.assertAlmostEqual(float(mp.col("fee_rate")[0]), 10.0)

    def test_miner_selects_highest_feerate_and_records_cutoff(self):
        mp = Mempool()
        fees = [1000, 4000, 2000, 3000]
        mp.add(make_batch(range(4), 100, fees, 10_000))
        miner = MinerAgent(capacity_vb=250)
        rec = miner.mine_block(mp, minute=5, height=1, blocks_total_after=1)
        self.assertEqual(rec.n_tx, 2)
        self.assertEqual(rec.used_vb, 200)
        self.assertEqual(rec.revenue_sat, 4000 + 3000)             # Rev_k = Σ f_i·s_i
        self.assertAlmostEqual(rec.cutoff, 30.0)                   # phí biên = feerate thấp nhất được chọn
        self.assertEqual(len(mp), 2)
        self.assertEqual(sorted(mp.col("id").tolist()), [0, 2])

    def test_empty_block_cutoff_nan(self):
        rec = MinerAgent(1000).mine_block(Mempool(), 0, 1, 1)
        self.assertTrue(math.isnan(rec.cutoff))
        self.assertEqual(rec.n_tx, 0)

    def test_full_block_flag(self):
        mp = Mempool()
        mp.add(make_batch(range(20), 100, 1000, 5000))
        rec = MinerAgent(1000).mine_block(mp, 0, 1, 1)
        self.assertTrue(rec.is_full)
        mp2 = Mempool()
        mp2.add(make_batch(range(2), 100, 1000, 5000))
        rec2 = MinerAgent(1000).mine_block(mp2, 1, 2, 2)
        self.assertFalse(rec2.is_full)

    def test_rbf_replaces_in_place_single_version(self):
        mp = Mempool()
        mp.add(make_batch([0, 1], 200, 2000, 8000, strategy=1))
        mp.bump(np.array([0]), np.array([2500]))
        self.assertEqual(len(mp), 2)                               # vẫn một phiên bản mỗi yêu cầu
        self.assertEqual(int(mp.col("fee")[0]), 2500)
        self.assertAlmostEqual(float(mp.col("fee_rate")[0]), 12.5)
        self.assertEqual(int(mp.col("rbf_count")[0]), 1)
        self.assertEqual(int(mp.col("initial_fee")[0]), 2000)      # giữ phí ban đầu

    def test_rbf_candidates_conditions(self):
        mp = Mempool()
        b = make_batch([0, 1, 2, 3], 200, 2000, 8000, strategy=np.array([1, 1, 1, 0]),
                       submit_blocks=np.array([0, 1, 0, 0]))
        b["fee"][2] = 8000                                         # đã chạm trần -> loại (ĐK3)
        mp.add(b)
        cand = mp.rbf_candidates(blocks_now=1)
        self.assertEqual(cand.tolist(), [0])    # id1 chưa chờ đủ (ĐK1), id2 chạm trần, id3 là STATIC

    def test_confirmed_removed_and_archived(self):
        mp = Mempool()
        mp.add(make_batch(range(5), 100, 1000, 5000))
        mp.confirm(np.array([1, 3]), minute_end=10, blocks_after=2, height=2)
        out = mp.finalize()
        self.assertEqual(len(out["id"]), 5)
        st = dict(zip(out["id"].tolist(), out["status"].tolist()))
        self.assertEqual(st[1], sim.STATUS_CONFIRMED)
        self.assertEqual(st[0], sim.STATUS_MEMPOOL)
        self.assertEqual(int(out["confirm_blocks"][1]), 2)
        self.assertEqual(mp.total_vb, 300)


class TestSimulatorInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = small_cfg(rbf_ratio=0.5, initial_feerates=(2.0, 10.0, 30.0), budget_sat=8000)
        cls.res = run_simulation(cls.cfg)

    def test_conservation_of_transactions(self):
        tx = self.res.tx
        self.assertEqual(len(tx["id"]), int(self.res.ticks["new_tx"].sum()))
        self.assertEqual(len(set(tx["id"].tolist())), len(tx["id"]))
        n_conf = int((tx["status"] == sim.STATUS_CONFIRMED).sum())
        self.assertEqual(n_conf, int(self.res.blocks["n_tx"].sum()))

    def test_block_capacity_respected(self):
        self.assertTrue((self.res.blocks["used_vb"] <= self.cfg.block_capacity_vb).all())

    def test_fee_never_exceeds_budget_and_never_decreases(self):
        tx = self.res.tx
        self.assertTrue((tx["fee"] <= tx["budget"]).all())
        self.assertTrue((tx["fee"] >= tx["initial_fee"]).all())
        static = tx["strategy"] == sim.STRATEGY_STATIC
        self.assertTrue((tx["fee"][static] == tx["initial_fee"][static]).all())    # STATIC giữ nguyên phí
        self.assertTrue((tx["rbf_count"][static] == 0).all())

    def test_confirm_blocks_at_least_one_and_time_consistent(self):
        tx = self.res.tx
        c = tx["status"] == sim.STATUS_CONFIRMED
        self.assertTrue((tx["confirm_blocks"][c] >= 1).all())
        self.assertTrue((tx["confirm_min"][c] > tx["submit_min"][c]).all())

    def test_ticks_and_mempool_consistency(self):
        tk = self.res.ticks
        self.assertEqual(len(tk), self.cfg.ticks)
        end_n = int((self.res.tx["status"] == sim.STATUS_MEMPOOL).sum())
        self.assertEqual(int(tk["mempool_tx_count"].iloc[-1]), end_n)
        self.assertEqual(int(tk["blocks_in_tick"].sum()), self.res.blocks_total)

    def test_deterministic_with_seed(self):
        r2 = run_simulation(self.cfg)
        self.assertTrue(np.array_equal(self.res.tx["fee"], r2.tx["fee"]))
        self.assertTrue(np.array_equal(self.res.tx["confirm_min"], r2.tx["confirm_min"]))

    def test_common_random_numbers_across_rbf_ratio(self):
        a = BitcoinSimulator(small_cfg(rbf_ratio=0.0))
        b = BitcoinSimulator(small_cfg(rbf_ratio=0.7))
        self.assertTrue(np.array_equal(a.arrival_counts, b.arrival_counts))
        self.assertTrue(np.array_equal(a.block_schedule, b.block_schedule))
        ra, rb = a.run(), b.run()
        self.assertTrue(np.array_equal(ra.tx["submit_min"], rb.tx["submit_min"]))
        self.assertTrue(np.array_equal(ra.tx["size"], rb.tx["size"]))
        s0 = rb.tx["strategy"] == 1
        s30 = run_simulation(small_cfg(rbf_ratio=0.3)).tx["strategy"] == 1
        self.assertTrue((s30 <= s0).all())            # tập RBF 30% là tập con của 70%

    def test_arrival_rate_matches_lambda(self):
        cfg = small_cfg(ticks=600, load_rho=1.0)
        r = run_simulation(cfg)
        self.assertAlmostEqual(r.ticks["new_tx"].mean(), cfg.lambda_tx(), delta=0.1 * cfg.lambda_tx())

    def test_block_rate_matches_poisson_assumption(self):
        sim_ = BitcoinSimulator(small_cfg(ticks=20_000, rbf_ratio=0.0, load_rho=0.01))
        self.assertAlmostEqual(sim_.block_schedule.mean(), sim.P_BLOCK_PER_MIN, delta=0.01)

    def test_observed_schedule_used(self):
        sched = tuple([1 if t % 10 == 9 else 0 for t in range(120)])
        r = run_simulation(small_cfg(ticks=120, block_schedule=sched))
        self.assertEqual(r.blocks_total, 12)
        self.assertEqual(r.blocks["minute"].tolist(), [t for t in range(120) if t % 10 == 9])

    def test_multiple_blocks_same_minute(self):
        sched = tuple([2 if t == 30 else 0 for t in range(60)])
        r = run_simulation(small_cfg(ticks=60, block_schedule=sched))
        self.assertEqual(r.blocks_total, 2)
        self.assertEqual(r.blocks["height"].tolist(), [1, 2])


class TestBehaviourAndHypotheses(unittest.TestCase):
    def test_uncongested_everyone_confirmed_next_block(self):
        r = run_simulation(small_cfg(ticks=400, load_rho=0.3, rbf_ratio=0.0, initial_feerates=(2.0, 30.0)))
        g = group_metrics(r, "fee_group")
        self.assertTrue((g["mean_wait_censored_min"] < 25).all())
        self.assertLess(abs(g["mean_conf_min"].iloc[0] - g["mean_conf_min"].iloc[1]), 5.0)

    def test_h1_higher_fee_helps_only_when_congested(self):
        base = small_cfg(ticks=600, block_capacity_vb=100_000)
        res = sim.run_h1(base, loads=(0.5, 2.0), fee_levels=(2.0, 10.0, 30.0), n_seeds=2)
        v = sim.verdict_h1(res.group_df)
        self.assertTrue(v["supported"], v["text"])
        self.assertGreater(v["gap_high_load"], v["gap_low_load"])

    def test_h2_rbf_beats_static_in_mixed_congested_market(self):
        base = small_cfg(ticks=720, load_rho=1.5, block_capacity_vb=100_000)
        res = sim.run_h2(base, budgets=(3000, 20000), n_seeds=2, design="mixed", rbf_share=0.5)
        d = sim.paired_delta(res.group_df, ["budget_sat"], "dsr")
        self.assertTrue((d["delta_mean"] > 0).all(), d)

    def test_h2_separate_design_runs(self):
        base = small_cfg(ticks=300, block_capacity_vb=100_000)
        res = sim.run_h2(base, budgets=(8000,), n_seeds=2, design="separate")
        self.assertEqual(set(res.group_df["group"]), {"STATIC", "RBF"})
        self.assertEqual(len(res.run_df), 4)

    def test_h3a_cutoff_increases_with_rbf_ratio(self):
        base = small_cfg(ticks=720, load_rho=1.5, block_capacity_vb=100_000)
        res = sim.run_h3a(base, ratios=(0.0, 0.7), n_seeds=2)
        m = res.run_df.groupby("rbf_ratio")["cutoff_mean"].mean()
        self.assertGreater(m.loc[0.7], m.loc[0.0])

    def test_h3b_large_tx_worse_off(self):
        base = small_cfg(ticks=720, block_capacity_vb=100_000)
        res = sim.run_h3b(base, sizes=(150, 400), budget_sat=6000, rbf_ratio=0.7, n_seeds=2)
        g = res.group_df.groupby("group")[["unconfirmed_at_deadline", "mean_wait_censored_min"]].mean()
        self.assertGreater(g.loc["400 vB", "unconfirmed_at_deadline"], g.loc["150 vB", "unconfirmed_at_deadline"])
        self.assertGreater(g.loc["400 vB", "mean_wait_censored_min"], g.loc["150 vB", "mean_wait_censored_min"])

    def test_expire_mode_removes_overdue(self):
        r = run_simulation(small_cfg(ticks=400, load_rho=2.0, expire_after_deadline=True))
        self.assertGreater(int((r.tx["status"] == sim.STATUS_EXPIRED).sum()), 0)
        self.assertGreater(int(r.ticks["expired_tx"].sum()), 0)

    def test_urgency_mode_profiles(self):
        r = run_simulation(small_cfg(ticks=300, population_mode="urgency", rbf_ratio=0.5))
        tx = r.tx
        shares = np.bincount(tx["urgency"], minlength=3) / len(tx["urgency"])
        self.assertTrue(np.allclose(shares, [0.2, 0.5, 0.3], atol=0.03))
        self.assertEqual(sorted(set(tx["deadline"][tx["urgency"] == 0].tolist())), [2])    # 20 phút = 2 khối
        self.assertEqual(sorted(set(tx["deadline"][tx["urgency"] == 1].tolist())), [6])
        self.assertEqual(sorted(set(tx["deadline"][tx["urgency"] == 2].tolist())), [24])
        cap = tx["budget"] / tx["size"]
        for u, (lo, hi) in enumerate(sim.URGENCY_CAP_RANGE):
            c = cap[tx["urgency"] == u]
            self.assertTrue((c >= lo - 1e-6).all() and (c <= hi + 1.0).all())
        low = tx["urgency"] == 2
        self.assertTrue(np.allclose(tx["initial_fee"][low] / tx["size"][low], 1.0))        # LOW bắt đầu 1 sat/vB

    def test_metrics_eligible_sample_and_ur(self):
        r = run_simulation(small_cfg(ticks=300, load_rho=1.5))
        g = group_metrics(r).iloc[0]
        self.assertLessEqual(g["n_eligible"], g["n_total"])
        self.assertAlmostEqual(g["ur_end"], 100 * g["n_in_mempool_end"] / g["n_total"])
        self.assertAlmostEqual(g["dsr"] + g["unconfirmed_at_deadline"], 100.0)

    def test_run_metrics_and_velocity(self):
        r = run_simulation(small_cfg(ticks=600, load_rho=1.5, rbf_ratio=0.7))
        m = run_metrics(r)
        self.assertGreater(m["cutoff_mean"], 10.0 - 1e-9)
        self.assertIn("cutoff_velocity", r.blocks.columns)
        b = r.blocks
        i = 3
        expected = (b["cutoff"][i] - b["cutoff"][i - 1]) / (b["minute"][i] - b["minute"][i - 1])
        self.assertAlmostEqual(b["cutoff_velocity"][i], expected)

    def test_stats_helpers(self):
        self.assertTrue(math.isnan(sim.ci95_halfwidth([1.0])))
        self.assertGreater(sim.ci95_halfwidth([1.0, 2.0, 3.0]), 0)
        df = pd.DataFrame({"k": ["a", "a", "b"], "x": [1.0, 3.0, 5.0]})
        agg = sim.aggregate_runs(df, ["k"], ["x"])
        self.assertAlmostEqual(agg.loc[agg.k == "a", "x_mean"].iloc[0], 2.0)

    def test_transactions_frame_export(self):
        r = run_simulation(small_cfg(ticks=120))
        df = r.transactions_frame(max_rows=50)
        self.assertLessEqual(len(df), 50)
        self.assertIn("wait_min", df.columns)


if __name__ == "__main__":
    unittest.main(verbosity=2)
