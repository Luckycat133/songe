import subprocess
from pathlib import Path

import pytest


def test_next_js_safe_http_url_and_hash_decode():
    next_js = (
        Path(__file__).resolve().parents[1] / "src" / "songe" / "ui" / "next.js"
    ).read_text(encoding="utf-8")
    assert "function safeHttpUrl(raw)" in next_js
    assert "termsHref = safeHttpUrl(d.terms_url)" in next_js
    assert "fromHash = decodeURIComponent(location.hash.slice(1))" in next_js
    assert "catch {\n      fromHash = '';\n    }" in next_js

    try:
        node = subprocess.run(
            [
                "node",
                "-e",
                """
const fs = require('fs');
const src = fs.readFileSync(process.argv[1], 'utf8');
const match = src.match(/function safeHttpUrl\\(raw\\)[\\s\\S]*?\\n\\}/);
if (!match) throw new Error('safeHttpUrl missing');
const location = { origin: 'http://127.0.0.1:7613' };
const fn = new Function('location', match[0] + '; return safeHttpUrl;')(location);
const assert = require('assert');
assert.strictEqual(fn('javascript:alert(1)'), null);
assert.strictEqual(fn('data:text/html,<script>alert(1)</script>'), null);
assert.strictEqual(fn('vbscript:msgbox(1)'), null);
assert.strictEqual(fn(''), null);
assert.strictEqual(fn('https://example.com/terms'), 'https://example.com/terms');
assert.strictEqual(fn('http://127.0.0.1:7613/terms'), 'http://127.0.0.1:7613/terms');
assert.strictEqual(fn('/terms'), 'http://127.0.0.1:7613/terms');
""",
                str(Path(__file__).resolve().parents[1] / "src" / "songe" / "ui" / "next.js"),
            ],
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        pytest.skip("node not installed")
    assert node.returncode == 0, node.stderr
