"""Check the release links collected from source templates."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import check_links


class ReleaseLinks(unittest.TestCase):
    def test_template_and_literal_share_a_target(self):
        repo = "https://github.com/OmniPotentRPC/rgmin"
        manual = "https://rgmin.rgoswami.me/"
        doi = "10.1234/example"
        with tempfile.TemporaryDirectory() as tmp, patch.object(check_links, "ROOT", Path(tmp)):
            root = Path(tmp)
            config = root / "meerkat.toml"
            template = repo + "/tree/v{version}"
            config.write_text(
                f'stats = "{manual}"\n[version]\n'
                f'files = [{{ path = ".zenodo.json", text = "{template}" }}]\n'
            )
            guide = root / "README.org"
            for version in ("2.2.2", "3.0.0-rc.1"):
                with self.subTest(version=version):
                    target = f"{repo}/tree/v{version}"
                    (root / "Cargo.toml").write_text(f'[package]\nversion = "{version}"\n')
                    guide.write_text(f"[[{target}][Source]] and doi:{doi}\n")
                    urls, dois = check_links.collect([config, guide])
                    self.assertEqual(
                        urls,
                        {target: {"meerkat.toml", "README.org"}, manual: {"meerkat.toml"}},
                    )
                    self.assertEqual(dois, {doi: {"README.org"}})

    def test_parentheses_inside_and_after_a_doi(self):
        andersen = "10.1016/0021-9991(83)90014-1"
        balanced = "10.1234/end(12)"
        with tempfile.TemporaryDirectory() as tmp, patch.object(check_links, "ROOT", Path(tmp)):
            guide = Path(tmp) / "guide.org"
            guide.write_text(f"(RATTLE, doi:{andersen}).\n(doi:{balanced}).\n")
            urls, dois = check_links.collect([guide])
            self.assertEqual(dois, {andersen: {"guide.org"}, balanced: {"guide.org"}})
            self.assertEqual(urls, {})

    def test_python_patterns_and_literal_links_in_the_same_file(self):
        base = "https://rgmin.rgoswami.me"
        escaped_host = base.replace(".", r"\.")
        with tempfile.TemporaryDirectory() as tmp, patch.object(check_links, "ROOT", Path(tmp)):
            source = Path(tmp) / "guide.py"
            source.write_text(
                f'group = r"{escaped_host}/(.*)"\n'
                f'chars = r"{escaped_host}/[^>]+"\n'
                f'url = "{base}/tutorials/quickstart.html"\n'
                f'broken = "{base}/missing.html"\n'
            )
            urls, _ = check_links.collect([source])
            self.assertEqual(
                urls,
                {
                    base + "/tutorials/quickstart.html": {"guide.py"},
                    base + "/missing.html": {"guide.py"},
                },
            )

    def test_missing_release_is_an_error(self):
        repo = "https://github.com/OmniPotentRPC/rgmin"
        with patch.object(check_links, "fetch", return_value=(404, "")) as fetch:
            result = check_links.check_url(repo + "/tree/v0.0.0")
        self.assertEqual(result, ("fail", "HTTP 404"))
        methods = [call.args[0].get_method() for call in fetch.call_args_list]
        self.assertEqual(methods, ["HEAD", "GET"])


if __name__ == "__main__":
    unittest.main()
