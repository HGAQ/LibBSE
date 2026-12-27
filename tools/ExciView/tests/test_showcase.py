"""Pages-only dependencies are deliberately absent from the NumPy core install."""

from importlib.util import find_spec
from pathlib import Path
import re
import tempfile
import unittest


HAS_SHOWCASE = all(find_spec(dep) for dep in ("markdown", "pymdownx", "matplotlib"))
if HAS_SHOWCASE:
    from docs.assets.generate_hero import generate_site, read_version, render_tutorial, write_pages


DTO_FIGURES = {
    "dto-benzene-population.webp": (
        "Excited-electron population and top three DTO mode weights during proton passage through benzene",
        "Total excited electrons N_ex(t) and the top three DTO modes during proton passage; "
        "the leading three pairs carry 86.5% of the final excitation.",
    ),
    "dto-benzene-orbitals.webp": (
        "Leading hole and excited-electron DTO densities for PySCF benzene with a bare point-charge proton",
        "Part A (fixed benzene 6-31G* basis): the excited electron polarizes toward the "
        "departing bare proton without transferring onto it.",
    ),
    "dto-qbach-pipeline.svg": (
        "QBACH modulus cube to unit-normalized density pipeline",
        "",
    ),
    "dto-qbach-orbitals.webp": (
        "Leading hole and excited-electron DTO densities from a plane-wave QBACH benzene-plus-proton simulation",
        "Part B (plane-wave QBACH): the leading hole stays on benzene while 41% of the excited "
        "electron rides away captured on the departing proton.",
    ),
}


@unittest.skipUnless(HAS_SHOWCASE, "Requires the Pages build dependencies")
class ShowcaseTests(unittest.TestCase):
    def test_release_uses_package_literal_without_import(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "exciview").mkdir()
            (root / "exciview/__init__.py").write_text(
                '__version__ = "1.2.3"\nraise AssertionError("do not import")\n'
            )
            self.assertEqual(read_version(root), "1.2.3")
            (root / "docs/tutorials").mkdir(parents=True)
            for name in ("dto", "average-density"):
                (root / f"docs/tutorials/{name}.md").write_text("# Title")
            write_pages(root, root)
            page = (root / "index.html").read_text(encoding="utf-8")
            self.assertEqual(page.count("v1.2.3"), 2)
            subpage = (root / "tutorials/dto.html").read_text(encoding="utf-8")
            self.assertIn('class="topbar-brand" href="../index.html"', subpage)
            self.assertIn('href="../index.html#flow"', subpage)
            self.assertIn('src="../assets/v2/exciview-emblem.svg"', subpage)
            self.assertNotIn('class="tutorial-toc"', subpage)

    def test_repository_pages(self):
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            generate_site(repo, out)
            assets = out / "assets/v2"
            expected_webps = {
                f"{Path(name).stem}-{theme}.webp"
                for name in DTO_FIGURES if name.endswith(".webp")
                for theme in ("light", "dark")
            }
            self.assertEqual({p.name for p in assets.glob("dto-*.webp")}, expected_webps)
            for filename in expected_webps:
                data = (assets / filename).read_bytes()
                self.assertEqual(data[:4], b"RIFF", filename)
                self.assertEqual(data[8:12], b"WEBP", filename)
                self.assertEqual(data, (repo / "docs/assets" / filename).read_bytes())
            home = (out / "index.html").read_text(encoding="utf-8")
            self.assertNotIn("mathjax", home.lower())
            formulas = re.findall(r'<div class="module-eq">(.*?)</div>', home, re.S)
            self.assertEqual(len(formulas), 6)
            self.assertNotIn("$", "".join(formulas))
            self.assertIn('data-tab="avg"', home)
            self.assertIn('python -m pip install exciview', home)
            self.assertNotIn('10.1021/acs.jctc.6c01133', home)
            self.assertNotIn('arXiv:2606.08350', home)
            periodic = home.split('>Periodic BSE@GW</span>', 1)[1].split('</li>', 1)[0]
            self.assertIn('href="https://doi.org/10.1021/acs.jctc.4c01245"', periodic)
            self.assertIn('<a href="https://arxiv.org/abs/2406.11122">arXiv:2406.11122</a>', periodic)
            for name, expected in (
                ("dto", tuple(DTO_FIGURES)),
                ("average-density", ("avg-density-mgo.png", "avg-density-weights.svg")),
            ):
                with self.subTest(tutorial=name):
                    page = (out / f"tutorials/{name}.html").read_text(encoding="utf-8")
                    before, article = page.split('<main class="tutorial-prose">')
                    self.assertIn('<aside class="tutorial-toc">', before)
                    self.assertIn('href="#prerequisites"', before)
                    self.assertIn('id="prerequisites"', article)
                    self.assertIn('python -m pip install exciview', article)
                    self.assertIn('class="tutorial-nav"', article)
                    self.assertNotIn("EXCIVIEW_FIGURE:", page)
                    figures = re.findall(r'<figure class="tutorial-figure">(.*?)</figure>', article, re.S)
                    self.assertNotIn("benzene-benchmark", page)
                    self.assertEqual(len(figures), len(expected))
                    for figure, asset in zip(figures, expected):
                        stem, ext = asset.rsplit(".", 1)
                        for theme in ("light", "dark"):
                            src = f"../assets/v2/{stem}-{theme}.{ext}"
                            self.assertIn(f'<a href="{src}" class="zoom-{theme}">', figure)
                            self.assertIn(f'<img class="img-{theme}" src="{src}"', figure)
                        if name == "dto":
                            alt, caption = DTO_FIGURES[asset]
                            self.assertEqual(figure.count(f'alt="{alt}"'), 2)
                            self.assertEqual(re.findall(r"<figcaption>(.*?)</figcaption>", figure),
                                             [caption] if caption else [])
                    self.assertIn('inlineMath: [["$", "$"]]', page)
                    self.assertIn('displayMath: [["$$", "$$"]]', page)
                    math = re.findall(r"([$]{1,2})(.+?)\1", article, re.S)
                    self.assertTrue(math)
                    for _, tex in math:
                        self.assertNotIn("<em>", tex)

    def test_diagram_attribute_order_and_alt_text(self):
        page = render_tutorial(
            '<p><img src="../assets/dto-qbach-pipeline-light.svg" title="Test" '
            'alt="A &amp; B"></p>'
        )
        self.assertEqual(page.count('alt="A &amp; B"'), 2)
        self.assertIn('../assets/v2/dto-qbach-pipeline-dark.svg', page)

    def test_math_survives_markdown_and_skips_code(self):
        tex = r"$w^{(h)}_{\mathbf{k}v} = \sum_c w_{\mathbf{k}vc}$"
        source = f"""| Weight |
| --- |
| {tex} |

$$
x_1 < y_2 & z_3 > 0
$$

`$inline_code$`

```sh
echo "$shell_var"
```
"""
        page = render_tutorial(source)
        self.assertIn(tex, page)
        self.assertIn("x_1 &lt; y_2 &amp; z_3 &gt; 0", page)
        self.assertNotIn("<em>", page)
        self.assertEqual(page.count('class="arithmatex"'), 2)
        self.assertIn("<code>$inline_code$</code>", page)
        self.assertIn("$shell_var", page)

    def test_local_and_manual_links_keep_fragments(self):
        page = render_tutorial(
            "[CLI](../cli-reference.md#8-exciview-dto) [DTO](dto.md#intro) "
            "[Average](average-density.md) [Here](#here) [Web](https://example.org/#there)"
        )
        for href in (
            "https://github.com/ruiyiQM/ExciView/blob/main/docs/cli-reference.md#8-exciview-dto",
            "dto.html#intro",
            "average-density.html",
            "#here",
            "https://example.org/#there",
        ):
            self.assertIn(f'href="{href}"', page)
