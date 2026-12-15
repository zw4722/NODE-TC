project = "NODE-TC"
release = "1.1.0"
extensions = ["myst_parser"]
html_theme = "pydata_sphinx_theme"
html_title = "NODE-TC"
html_theme_options = {"github_url": "https://github.com/zw4722/NODE-TC"}
html_static_path = ["_static"]
exclude_patterns = ["_build"]

html_css_files = ["home.css"]
html_show_sourcelink = False

def build_downloads(app, exception):
    """Build from this checkout so the docs never serve a stale wheel or skill."""
    if exception or app.builder.name != "html":
        return
    import subprocess, zipfile
    from pathlib import Path
    repo = Path(app.srcdir).parent
    target = Path(app.outdir) / "_static"
    subprocess.run(["uv", "build", "--wheel", "--out-dir", str(target)], cwd=repo, check=True)
    with zipfile.ZipFile(target / "followup-demo.zip", "w", zipfile.ZIP_DEFLATED) as demo:
        for name in ("followup.csv", "analyze.py"):
            demo.write(repo / "examples" / name, name)
    skill = repo / "skills" / "node-tc"
    with zipfile.ZipFile(target / "node-tc-skill.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
        for name in ("SKILL.md", "scripts/analyze.py", "assets/followup.csv"):
            bundle.write(skill / name, "node-tc/" + name)

def setup(app):
    app.connect("build-finished", build_downloads)
