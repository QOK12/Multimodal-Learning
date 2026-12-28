"""Use physical files and a tiny deterministic encoder, without model downloads."""
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

from assistant import cli, papers
from assistant.vector_store import VectorStore


class Encoder:
    def encode(self, strings):
        return torch.tensor([[float(t == 'A'), float(t != 'A')] for t in strings])

    encode_queries = encode


class CliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.db = self.root / 'idx'
        for obj, name, replacement in [
            (papers.pdf, 'extract_text', lambda path: Path(path).read_text()),
            (papers.embedding, 'get_text_encoder', lambda: Encoder()),
            (papers.llm, 'get_llm_classifier', lambda: None),
        ]:
            mock = patch.object(obj, name, replacement)
            mock.start()
            self.addCleanup(mock.stop)

    def call(self, *args):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            self.assertEqual(0, cli.main(list(map(str, args)) + ['--store', str(self.db)]))
        return stdout.getvalue().splitlines()

    def test_index_and_moves(self):
        a = self.root / 'a.pdf'
        b = self.root / 'b.pdf'
        a.write_text('A')
        b.write_text('B')
        self.call('index_papers', self.root)
        self.call('add_paper', a, '--topics', 'A,B')
        for _ in range(2):
            self.call('organize_papers', self.root, '--topics', 'A,B')
        paths = self.call('search_paper', 'A', '--files-only')
        self.assertEqual(paths,[str(self.root/'A/a.pdf'), str(self.root/'B/b.pdf')])
        self.assertTrue(all(Path(p).exists() for p in paths))
        self.assertEqual(len(VectorStore(self.db).load('papers')[1]), 2)

    def test_add_copy_and_collision(self):
        a = self.root / 'a.pdf'
        a.write_text('A')
        self.call('add_paper', a, '--topics', 'A,B', '--copy')
        self.assertTrue(a.exists())
        self.call('add_paper', a, '--topics', 'A,B')
        self.assertEqual(len(self.call('search_paper', 'A', '--files-only')), 2)
        self.assertTrue((self.root/'A/a_2.pdf').exists())

    def test_file_output(self):
        with patch.object(cli.image_mod, 'search_images', return_value=[dict(file='a.jpg')]):
            self.assertEqual(self.call('search_image', 'cat', '--files-only'), ['a.jpg'])

    def test_reclassify_indexed_files(self):
        folder = self.root / 'A'
        folder.mkdir()
        (folder / 'one.pdf').write_text('A')
        (folder / 'two.pdf').write_text('B')
        self.call('index_papers', self.root)
        self.call('organize_papers', self.root, '--topics', 'A,B', '--reclassify')
        paths = self.call('search_paper', 'B', '--files-only')
        self.assertEqual(paths, [str(self.root/'B/two.pdf'), str(folder/'one.pdf')])
        self.assertFalse((folder/'two.pdf').exists())

    def test_batch_copy_twice(self):
        a = self.root / 'a.pdf'
        a.write_text('A')
        self.call('index_papers', self.root)
        for _ in range(2):
            self.call('organize_papers', self.root, '--topics', 'A,B', '--copy')
        self.assertTrue(a.exists())
        self.assertEqual(len(list(self.root.rglob('*.pdf'))), 2)
        self.assertEqual(len(self.call('search_paper', 'A', '--files-only')), 2)
