"""File-backed host storage for the offloaded Qwen4-Exp PLE table.

CPU part: the allocator builds a sparse file of exactly the table's size, hands
back a tensor with the requested shape/dtype whose writes land in the file and
survive a re-open, reuses the file across calls, replaces one of the wrong size,
and the prefetcher computes the right page set and honours its size floor. The
resident-set trimmer measures only its own mapping, drops its pages once over
budget without losing what was written through them, and is off when the budget
is zero or the mapping is pinned.

Shared backend (CPU, registration stubbed): an attacher sees the creator's
bytes through the descriptor it is handed; a shape, size or checksum mismatch
is refused; two servers starting at once end with one table; an attacher
reports a creator that exits before publishing, and a server started after the
creator exited creates a new table; without a huge-page tmpfs the creator
falls back to a memfd and says so. From the same args, a creator keeps
--hicache-size and the Mamba share and an attacher takes the attached ones.

GPU part (skipped unless the device reads pageable host memory through the host
page tables, i.e. unified-memory parts such as GB10): the production Triton
gather kernel reading from the file-backed table matches a torch gather.
"""

import contextlib
import ctypes
import multiprocessing
import os
import tempfile
import time
import unittest
from unittest import mock

import torch

from sglang.srt.models.qwen4_exp_ple_table import (
    PleFilePrefetcher,
    PleFileRssTrimmer,
    PleSharedTable,
    _ple_shared_memory_fd,
    _mapping_rss_bytes,
    allocate_ple_host_table,
    default_ple_shared_name,
    default_ple_table_dir,
    device_uses_host_page_tables,
    make_ple_file_prefetcher,
    make_ple_file_rss_trimmer,
    ple_table_checksum,
    ple_table_file_name,
    ple_table_sample_digest,
    size_host_cache_for_role,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import create_context, get_memory, use_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=14, suite="base-a-test-cpu")


class TestPleFileTableAllocator(CustomTestCase):
    def test_file_is_sparse_and_sized_exactly(self):
        with tempfile.TemporaryDirectory() as d:
            table = allocate_ple_host_table((1000, 160), torch.float8_e4m3fn, "file", d)
            path = os.path.join(
                d, ple_table_file_name((1000, 160), torch.float8_e4m3fn)
            )
            self.assertTrue(os.path.exists(path))
            self.assertEqual(os.path.getsize(path), 1000 * 160)
            self.assertEqual(tuple(table.shape), (1000, 160))
            self.assertEqual(table.dtype, torch.float8_e4m3fn)
            # Sparse: nothing written yet, so (almost) no blocks allocated.
            self.assertLess(os.stat(path).st_blocks * 512, 64 * 1024)

    def test_writes_persist_and_file_is_reused(self):
        with tempfile.TemporaryDirectory() as d:
            shape, dtype = (64, 32), torch.bfloat16
            table = allocate_ple_host_table(shape, dtype, "file", d)
            row = torch.arange(32, dtype=torch.float32).to(dtype)
            table[7].copy_(row)  # what the weight loader does, row by row
            del table
            again = allocate_ple_host_table(shape, dtype, "file", d)
            self.assertTrue(torch.equal(again[7].float(), row.float()))
            self.assertEqual(len(os.listdir(d)), 1)

    def test_wrong_sized_file_is_replaced(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, ple_table_file_name((8, 8), torch.bfloat16))
            with open(path, "wb") as f:
                f.write(b"\x01" * 10)
            table = allocate_ple_host_table((8, 8), torch.bfloat16, "file", d)
            self.assertEqual(os.path.getsize(path), 8 * 8 * 2)
            self.assertEqual(tuple(table.shape), (8, 8))

    def test_tag_separates_tensor_parallel_shards(self):
        with tempfile.TemporaryDirectory() as d:
            a = allocate_ple_host_table(
                (8, 8), torch.bfloat16, "file", d, tag="rows0-8"
            )
            b = allocate_ple_host_table(
                (8, 8), torch.bfloat16, "file", d, tag="rows8-16"
            )
            a.fill_(1.0)
            self.assertEqual(len(os.listdir(d)), 2)
            self.assertTrue(torch.all(b.float() == 0.0))
            self.assertIn(
                "rows8-16", ple_table_file_name((8, 8), torch.bfloat16, "rows8-16")
            )

    def test_default_dir_is_per_checkpoint(self):
        with mock.patch.dict(os.environ, {"SGLANG_QWEN4_PLE_FILE_DIR": "/cache/ple"}):
            a = default_ple_table_dir("RadixArk/Qwen3.8-Flash-Next-NVFP4")
            b = default_ple_table_dir("/root/.cache/huggingface/flashnext-fp8/")
            self.assertEqual(a, "/cache/ple/RadixArk_Qwen3.8-Flash-Next-NVFP4")
            self.assertEqual(b, "/cache/ple/root_.cache_huggingface_flashnext-fp8")
            self.assertNotEqual(a, b)

    def test_unknown_backend_rejected(self):
        with self.assertRaises(ValueError):
            allocate_ple_host_table((4, 4), torch.bfloat16, "nvme", None)

    def test_pinned_backend_unchanged(self):
        if not torch.cuda.is_available():
            self.skipTest("pinned memory needs a CUDA runtime")
        table = allocate_ple_host_table((4, 4), torch.bfloat16, "pinned", None)
        self.assertTrue(table.is_pinned())
        self.assertIsNone(make_ple_file_prefetcher(table))


class TestPleFilePrefetcher(CustomTestCase):
    def test_page_set_covers_row_start_and_end(self):
        # 160-byte rows: row 25 spans bytes 4000-4159, i.e. pages 0 and 1.
        pages = PleFilePrefetcher.pages_for_rows(torch.tensor([25, 0]), 160)
        self.assertEqual(pages, [0, 1])
        pages = PleFilePrefetcher.pages_for_rows(torch.tensor([1000, 1000]), 160)
        self.assertEqual(pages, [39])  # dedup, single page

    def test_enqueue_uses_local_tp_offsets_and_ignores_other_shards(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.bin")
            with open(path, "wb") as f:
                f.truncate(8192)
            pf = PleFilePrefetcher(path, row_bytes=160, min_rows=1)
            try:
                with mock.patch("os.posix_fadvise") as fadvise:
                    self.assertFalse(
                        pf.enqueue(
                            torch.tensor([999, 1032]), vocab_start=1000, vocab_end=1032
                        )
                    )
                    self.assertTrue(
                        pf.enqueue(
                            torch.tensor([999, 1000, 1025, 1032]),
                            vocab_start=1000,
                            vocab_end=1032,
                        )
                    )
                    pf._pool.shutdown(wait=True)
                    self.assertEqual(
                        sorted(c.args[1] for c in fadvise.call_args_list), [0, 4096]
                    )
            finally:
                pf.close()

    def test_enqueue_respects_min_rows_and_advises_pages(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.bin")
            with open(path, "wb") as f:
                f.truncate(1 << 20)
            pf = PleFilePrefetcher(path, row_bytes=160, min_rows=4)
            try:
                self.assertFalse(pf.enqueue(torch.tensor([1, 2, 3])))
                with mock.patch("os.posix_fadvise") as fadvise:
                    self.assertTrue(pf.enqueue(torch.tensor([0, 1, 2, 30])))
                    pf._pool.shutdown(wait=True)
                    offsets = sorted(c.args[1] for c in fadvise.call_args_list)
                    # rows 0-2 live in page 0; row 30 (bytes 4800-4959) in page 1
                    self.assertEqual(offsets, [0, 4096])
            finally:
                pf.close()


class TestSmapsParsing(CustomTestCase):
    """The parser runs anywhere; only the live mapping needs Linux."""

    SMAPS = """00400000-00401000 r--p 00000000 08:01 1  /usr/bin/x
Size:                  4 kB
Rss:                   4 kB
7f0000000000-7f0004000000 rw-s 00000000 08:01 2  /cache/ple/table.bin
Size:              65536 kB
Rss:               32768 kB
7f0004000000-7f0008000000 rw-s 00000000 08:01 2  /cache/ple/table.bin
Size:              65536 kB
Rss:                1024 kB
7f0100000000-7f0100001000 rw-p 00000000 00:00 0
Size:                  4 kB
Rss:                   4 kB
"""

    def _rss(self, addr, nbytes):
        with tempfile.NamedTemporaryFile("w", suffix=".smaps", delete=False) as f:
            f.write(self.SMAPS)
            path = f.name
        try:
            return _mapping_rss_bytes(addr, nbytes, smaps_path=path)
        finally:
            os.unlink(path)

    def test_sums_every_vma_of_the_table_and_nothing_else(self):
        # The table spans both of its VMAs; the unrelated ones must not count.
        self.assertEqual(self._rss(0x7F0000000000, 0x8000000), (32768 + 1024) * 1024)

    def test_counts_a_partially_overlapping_vma(self):
        # A range ending inside the first VMA still needs that VMA's pages.
        self.assertEqual(self._rss(0x7F0000000000, 0x1000), 32768 * 1024)

    def test_ignores_unrelated_mappings(self):
        self.assertEqual(self._rss(0x7F0200000000, 0x1000), 0)

    def test_missing_smaps_is_reported_as_unknown(self):
        self.assertIsNone(
            _mapping_rss_bytes(0x1000, 0x1000, smaps_path="/nonexistent/smaps")
        )


class TestPleFileRssTrimmerConfig(CustomTestCase):
    def test_budget_zero_disables_the_trimmer(self):
        with tempfile.TemporaryDirectory() as d:
            table = allocate_ple_host_table((64, 32), torch.bfloat16, "file", d)
            with mock.patch.dict(
                os.environ, {"SGLANG_QWEN4_PLE_FILE_RSS_BUDGET_GB": "0"}
            ):
                self.assertIsNone(make_ple_file_rss_trimmer(table))

    def test_pinned_table_has_no_trimmer(self):
        if not torch.cuda.is_available():
            self.skipTest("pinned memory needs a CUDA runtime")
        table = allocate_ple_host_table((4, 4), torch.bfloat16, "pinned", None)
        self.assertIsNone(make_ple_file_rss_trimmer(table))


@unittest.skipUnless(
    os.path.exists("/proc/self/smaps"),
    "the resident set of a mapping is only readable on Linux",
)
class TestPleFileRssTrimmer(CustomTestCase):
    # 64 MiB: large enough that the Rss of the mapping stands out, small
    # enough to write in a CPU test.
    SHAPE = (32768, 1024)
    NBYTES = 32768 * 1024 * 2

    def _trimmer(self, table, budget_bytes):
        return PleFileRssTrimmer(
            addr=table.data_ptr(),
            nbytes=self.NBYTES,
            budget_bytes=budget_bytes,
            interval_s=3600.0,
            chunk_bytes=16 << 20,  # several chunks, as in production
        )

    def test_measures_its_own_mapping_only(self):
        with tempfile.TemporaryDirectory() as d:
            table = allocate_ple_host_table(self.SHAPE, torch.bfloat16, "file", d)
            trimmer = self._trimmer(table, 0)
            empty = trimmer.mapping_rss_bytes()
            table.fill_(1.0)  # touches every page
            touched = trimmer.mapping_rss_bytes()
            self.assertIsNotNone(touched)
            self.assertGreater(touched, empty)
            self.assertGreater(touched, self.NBYTES // 2)
            # Never the whole process: only the VMAs backing this table.
            self.assertLessEqual(touched, self.NBYTES + (16 << 20))

    def test_over_budget_drops_pages_and_keeps_the_data(self):
        with tempfile.TemporaryDirectory() as d:
            table = allocate_ple_host_table(self.SHAPE, torch.bfloat16, "file", d)
            table.fill_(1.0)
            table[7][3] = 2.0
            trimmer = self._trimmer(table, budget_bytes=1 << 20)
            before = trimmer.mapping_rss_bytes()
            freed = trimmer.trim_once()
            after = trimmer.mapping_rss_bytes()
            self.assertGreater(freed, 0)
            self.assertLess(after, before // 2)
            # MADV_DONTNEED on a shared file mapping drops the page-table
            # entries, not the page cache: the writes are still there.
            self.assertEqual(table[7][3].item(), 2.0)
            self.assertEqual(table[9][3].item(), 1.0)

    def test_under_budget_is_a_no_op(self):
        with tempfile.TemporaryDirectory() as d:
            table = allocate_ple_host_table(self.SHAPE, torch.bfloat16, "file", d)
            table.fill_(1.0)
            trimmer = self._trimmer(table, budget_bytes=self.NBYTES * 4)
            before = trimmer.mapping_rss_bytes()
            self.assertEqual(trimmer.trim_once(), 0)
            self.assertEqual(trimmer.mapping_rss_bytes(), before)

    def test_factory_starts_and_stops_a_thread(self):
        with tempfile.TemporaryDirectory() as d:
            table = allocate_ple_host_table((64, 32), torch.bfloat16, "file", d)
            with mock.patch.dict(
                os.environ,
                {
                    "SGLANG_QWEN4_PLE_FILE_RSS_BUDGET_GB": "1",
                    "SGLANG_QWEN4_PLE_FILE_RSS_INTERVAL_S": "3600",
                },
            ):
                trimmer = make_ple_file_rss_trimmer(table)
            self.assertIsNotNone(trimmer)
            try:
                self.assertTrue(trimmer._thread.is_alive())
            finally:
                trimmer.close()
                trimmer._thread.join(timeout=5)
            self.assertFalse(trimmer._thread.is_alive())


_SHAPE, _DTYPE, _TAG = (64, 32), torch.bfloat16, "rows0-64"


def _no_register(ptr, nbytes):
    pass


def _open_shared(path, shape=_SHAPE, dtype=_DTYPE, wait_s=20.0, role="auto"):
    return PleSharedTable(
        path, shape, dtype, _TAG, register=_no_register, wait_s=wait_s, role=role
    )


_ATTACHED_SIZES = {
    "SGLANG_QWEN4_PLE_SHARED_ATTACHED_HICACHE_SIZE": "328",
    "SGLANG_QWEN4_PLE_SHARED_ATTACHED_HICACHE_MAMBA_SIZE_GB": "72",
}


@contextlib.contextmanager
def _server(env):
    """One server's args (--hicache-size 278, Mamba share 61) and ``env``."""
    context = create_context(
        ServerArgs(model_path="dummy", hicache_size=278), role="test"
    )
    with (
        use_context(context),
        mock.patch.dict(os.environ, env),
        envs.SGLANG_HICACHE_MAMBA_SIZE_GB.override(61),
    ):
        yield


def _early_attacher(path, results, done):
    shared = _open_shared(path, role="attacher")
    shared.finish_load()
    results.put((shared.creator, tuple(shared.inode), ple_table_checksum(shared.bytes)))
    done.wait(20)


def _fill(table):
    table.copy_(torch.arange(table.numel(), dtype=torch.float32).view_as(table))


def _starter(path, barrier, results):
    """One server start: open, fill if creator (as the weight loader does), finish, and
    stay up until the other one has too (the creator hands out the table while it lives)."""
    barrier.wait()
    shared = _open_shared(path)
    if shared.creator:
        _fill(shared.table)
    shared.finish_load()
    results.put((shared.creator, tuple(shared.inode), ple_table_checksum(shared.bytes)))
    barrier.wait()


def _creator_that_exits(path, opened, release, publish):
    shared = _open_shared(path)
    _fill(shared.table)
    if publish:
        shared.finish_load()
    opened.set()
    release.wait(20)
    os._exit(0)


@unittest.skipUnless(
    os.path.exists("/proc/self/smaps"), "flock and fork as on the Linux servers"
)
class TestPleSharedTable(CustomTestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._dir.name, "t")
        self.ctx = multiprocessing.get_context("fork")

    def tearDown(self):
        self._dir.cleanup()

    def test_attacher_sees_the_creators_bytes(self):
        creator = _open_shared(self.path)
        self.assertTrue(creator.creator)
        _fill(creator.table)
        creator.finish_load()
        attacher = _open_shared(self.path)
        self.assertFalse(attacher.creator)
        attacher.finish_load()
        self.assertEqual(attacher.inode, creator.inode)
        self.assertNotEqual(attacher.table.data_ptr(), creator.table.data_ptr())
        self.assertTrue(torch.equal(attacher.table, creator.table))
        # One copy: a write through one mapping is seen through the other.
        creator.table[5][7] = -3.0
        self.assertEqual(attacher.table[5][7].item(), -3.0)
        # No file holds the table, only the rendezvous.
        self.assertEqual(sorted(os.listdir(self._dir.name)), ["t.json", "t.lock"])

    def test_shape_mismatch_is_refused(self):
        creator = _open_shared(self.path)
        _fill(creator.table)
        creator.finish_load()
        # Same bytes, other shape: refused once the publication is read.
        transposed = _open_shared(self.path, shape=(32, 64))
        with self.assertRaisesRegex(ValueError, "shape"):
            transposed.finish_load()
        # Other size: refused before it is mapped.
        with self.assertRaisesRegex(ValueError, "bytes"):
            _open_shared(self.path, shape=(128, 32))

    def test_dtype_mismatch_is_refused(self):
        creator = _open_shared(self.path)
        _fill(creator.table)
        creator.finish_load()
        other = _open_shared(self.path, shape=(64, 64), dtype=torch.float8_e4m3fn)
        with self.assertRaisesRegex(ValueError, "dtype"):
            other.finish_load()

    def test_checksum_mismatch_is_refused(self):
        creator = _open_shared(self.path)
        _fill(creator.table)
        creator.finish_load()
        creator.bytes[100] ^= 0xFF
        attacher = _open_shared(self.path)
        with self.assertRaisesRegex(ValueError, "checksum"):
            attacher.finish_load()

    def test_two_concurrent_starters_end_with_one_table(self):
        for _ in range(3):
            for name in os.listdir(self._dir.name):
                os.unlink(os.path.join(self._dir.name, name))
            barrier = self.ctx.Barrier(2)
            results = self.ctx.Queue()
            procs = [
                self.ctx.Process(target=_starter, args=(self.path, barrier, results))
                for _ in range(2)
            ]
            for p in procs:
                p.start()
            got = [results.get(timeout=60) for _ in procs]
            for p in procs:
                p.join(timeout=60)
                self.assertEqual(p.exitcode, 0)
            self.assertEqual(sorted(c for c, _, _ in got), [False, True])
            self.assertEqual(len({inode for _, inode, _ in got}), 1)
            self.assertEqual(len({s for _, _, s in got}), 1)
            self.assertEqual(sorted(os.listdir(self._dir.name)), ["t.json", "t.lock"])

    def test_creator_exit_before_publishing_is_reported(self):
        opened, release = self.ctx.Event(), self.ctx.Event()
        proc = self.ctx.Process(
            target=_creator_that_exits, args=(self.path, opened, release, False)
        )
        proc.start()
        self.assertTrue(opened.wait(60))
        attacher = _open_shared(self.path)
        self.assertFalse(attacher.creator)
        release.set()
        proc.join(timeout=60)
        with self.assertRaisesRegex(RuntimeError, "exited before"):
            attacher.finish_load()

    def test_restart_after_the_creator_exited_creates_a_new_table(self):
        opened, release = self.ctx.Event(), self.ctx.Event()
        proc = self.ctx.Process(
            target=_creator_that_exits, args=(self.path, opened, release, True)
        )
        proc.start()
        self.assertTrue(opened.wait(60))
        release.set()
        proc.join(timeout=60)
        again = _open_shared(self.path)
        self.assertTrue(again.creator)
        # The exited creator's publication describes memory nobody can be handed any more.
        self.assertFalse(os.path.exists(self.path + ".json"))
        _fill(again.table)
        again.finish_load()
        attacher = _open_shared(self.path)
        attacher.finish_load()
        self.assertEqual(attacher.inode, again.inode)

    def test_attacher_role_waits_for_a_creator_that_starts_later(self):
        results, done = self.ctx.Queue(), self.ctx.Event()
        proc = self.ctx.Process(target=_early_attacher, args=(self.path, results, done))
        proc.start()
        time.sleep(1.0)
        creator = _open_shared(self.path, role="creator")
        self.assertTrue(creator.creator)
        _fill(creator.table)
        creator.finish_load()
        attached, inode, checksum = results.get(timeout=60)
        done.set()
        proc.join(timeout=60)
        self.assertEqual(proc.exitcode, 0)
        self.assertFalse(attached)
        self.assertEqual(list(inode), creator.inode)
        self.assertEqual(checksum, ple_table_checksum(creator.bytes))

    def test_attacher_role_without_a_creator_times_out_and_never_creates(self):
        with self.assertRaisesRegex(TimeoutError, "no creator"):
            _open_shared(self.path, wait_s=0.5, role="attacher")
        self.assertTrue(_open_shared(self.path, role="creator").creator)

    def test_creator_role_next_to_a_live_creator_is_refused(self):
        first = _open_shared(self.path, role="creator")
        _fill(first.table)
        first.finish_load()
        with self.assertRaisesRegex(RuntimeError, "one creator per node"):
            _open_shared(self.path, role="creator")
        with self.assertRaisesRegex(ValueError, "expected auto"):
            _open_shared(self.path, role="leader")

    def test_remap_maps_dropped_pages_again(self):
        creator = _open_shared(self.path)
        _fill(creator.table)
        creator.finish_load()
        self.assertEqual(creator.remap(), 0)
        before = creator.table.clone()
        libc = ctypes.CDLL(None, use_errno=True)
        ptr = ctypes.c_void_p(creator.bytes.data_ptr())
        n = ctypes.c_size_t(creator.nbytes)
        self.assertEqual(libc.munlock(ptr, n), 0)
        # MADV_DONTNEED drops the page-table entries; the tmpfs file keeps the bytes.
        self.assertEqual(libc.madvise(ptr, n, 4), 0)
        self.assertEqual(creator.remap(), creator._pages)
        self.assertEqual(creator.remap(), 0)
        self.assertTrue(torch.equal(creator.table, before))

    def test_attacher_times_out_while_the_creator_lives(self):
        creator = _open_shared(self.path)
        attacher = _open_shared(self.path, wait_s=0.5)
        with self.assertRaises(TimeoutError):
            attacher.finish_load()
        self.assertTrue(creator.creator)

    def _sizes(self, shared, env):
        with _server(env):
            size_host_cache_for_role(shared)
            return get_memory().hicache_size, envs.SGLANG_HICACHE_MAMBA_SIZE_GB.get()

    def test_the_same_args_size_a_creator_and_an_attacher(self):
        creator = _open_shared(self.path)
        _fill(creator.table)
        creator.finish_load()
        attacher = _open_shared(self.path)
        self.assertEqual(self._sizes(creator, _ATTACHED_SIZES), (278, 61.0))
        with self.assertLogs("sglang.srt.models.qwen4_exp_ple_table", "INFO") as logs:
            self.assertEqual(self._sizes(attacher, _ATTACHED_SIZES), (328, 72.0))
        self.assertIn(
            "sized as attacher (role auto): --hicache-size 328, "
            "SGLANG_HICACHE_MAMBA_SIZE_GB 72.0",
            logs.output[-1],
        )

    def test_unset_attached_sizes_change_nothing(self):
        creator = _open_shared(self.path)
        _fill(creator.table)
        creator.finish_load()
        attacher = _open_shared(self.path)
        self.assertEqual(self._sizes(creator, {}), (278, 61.0))
        self.assertEqual(self._sizes(attacher, {}), (278, 61.0))

    def test_allocator_names_the_table_and_attaches_it(self):
        with (
            _server(_ATTACHED_SIZES),
            mock.patch(
                "sglang.srt.models.qwen4_exp_ple_table._cuda_host_register",
                _no_register,
            ),
        ):
            table = allocate_ple_host_table(
                _SHAPE, _DTYPE, "shared", self._dir.name, tag=_TAG, shared_name="job7"
            )
            self.assertEqual(get_memory().hicache_size, 278)
        shared = table._sglang_ple_shared
        self.assertIs(shared.table, table)
        self.assertTrue(shared.creator)
        self.assertEqual(
            os.path.basename(shared.path),
            "job7-" + ple_table_file_name(_SHAPE, _DTYPE, _TAG),
        )
        self.assertIsNone(make_ple_file_prefetcher(table))
        self.assertIsNone(make_ple_file_rss_trimmer(table))

    def test_creator_takes_a_private_huge_tmpfs_or_says_why_not(self):
        creator = _open_shared(self.path)
        self.assertIn(creator.backing, ("tmpfs huge=always", "memfd"))
        if creator.backing == "tmpfs huge=always":
            # Its own mount, not /dev/shm (which has no huge pages on the VR200 nodes).
            self.assertNotEqual(
                os.fstat(creator._fd).st_dev, os.stat("/dev/shm").st_dev
            )

    def test_without_a_huge_tmpfs_the_creator_falls_back_to_a_memfd(self):
        with (
            mock.patch(
                "sglang.srt.models.qwen4_exp_ple_table._HUGE_TMPFS_HELPER",
                "raise SystemExit('unshare: Operation not permitted')",
            ),
            self.assertLogs("sglang.srt.models.qwen4_exp_ple_table", "WARNING") as logs,
        ):
            creator = _open_shared(self.path)
        self.assertEqual(creator.backing, "memfd")
        (warning,) = [line for line in logs.output if "KiB pages" in line]
        self.assertIn("Operation not permitted", warning)
        _fill(creator.table)
        creator.finish_load()
        attacher = _open_shared(self.path)
        attacher.finish_load()
        self.assertTrue(torch.equal(attacher.table, creator.table))

    def test_memory_fd_has_the_requested_size(self):
        fd, _ = _ple_shared_memory_fd(3 << 20)
        try:
            self.assertEqual(os.fstat(fd).st_size, 3 << 20)
        finally:
            os.close(fd)

    def test_default_name_is_per_job_and_checkpoint(self):
        with mock.patch.dict(os.environ, {"SLURM_JOB_ID": "188199"}):
            self.assertEqual(
                default_ple_shared_name("/model/"), "sglang-ple-188199-model"
            )

    def test_checksum_sees_one_flipped_byte_and_odd_tails(self):
        data = torch.randint(0, 256, (1000 * 8 + 3,), dtype=torch.uint8)
        before = ple_table_checksum(data)
        self.assertEqual(before, ple_table_checksum(data.clone()))
        data[-1] ^= 1
        self.assertNotEqual(before, ple_table_checksum(data))
        data[-1] ^= 1
        data[17] ^= 1
        self.assertNotEqual(before, ple_table_checksum(data))

    def test_sample_digest_reads_seeded_chunks(self):
        step = 16 << 20
        data = torch.zeros(8 * step, dtype=torch.uint8)
        seed = "0" * 64
        before = ple_table_sample_digest(data, seed)
        self.assertEqual(before, ple_table_sample_digest(data.clone(), seed))
        # 64 draws over 8 chunks: every chunk is sampled.
        data[5 * step + 3] = 1
        self.assertNotEqual(before, ple_table_sample_digest(data, seed))


@unittest.skipUnless(
    torch.cuda.is_available() and device_uses_host_page_tables(0) is True,
    "needs a device that reads pageable host memory through the host page tables",
)
class TestPleFileTableGatherOnDevice(CustomTestCase):
    def test_triton_gather_reads_file_backed_table(self):
        import triton

        from sglang.srt.models.qwen4_exp import (
            _gather_ple_embedding_from_pinned_kernel,
        )

        rows, dim = 4096, 160
        with tempfile.TemporaryDirectory() as d:
            table = allocate_ple_host_table((rows, dim), torch.bfloat16, "file", d)
            table.copy_(torch.randn(rows, dim).to(torch.bfloat16))
            ids = torch.randint(0, rows, (2048,), device="cuda")
            out = torch.empty(2048, dim, dtype=torch.bfloat16, device="cuda")
            _gather_ple_embedding_from_pinned_kernel[(ids.numel(),)](
                table.data_ptr(),
                ids,
                out,
                embedding_dim=dim,
                tp_vocab_start=0,
                tp_vocab_end=rows,
                is_fp8=False,
                BLOCK_D=triton.next_power_of_2(dim),
            )
            torch.cuda.synchronize()
            expected = table[ids.cpu()].to("cuda")
            self.assertTrue(torch.equal(out, expected))


if __name__ == "__main__":
    unittest.main()
