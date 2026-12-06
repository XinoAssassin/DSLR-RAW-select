"""Static checks for lrplugin/RawSelectBridge.lrplugin (Lightroom Classic, Lua 5.1).

Lightroom is not available in CI, so these tests lex the Lua sources: encoding, balanced
blocks and brackets, manifest keys, the exact server API paths, and that the plugin never
deletes files or writes XMP. If ``lupa`` is installed, Json.lua and RejectPaths.lua are also
executed.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

PLUGIN_DIR = Path(__file__).resolve().parents[2] / "lrplugin" / "RawSelectBridge.lrplugin"
REQUIRED_LUA = ["Info.lua", "Json.lua", "PluginInfoProvider.lua", "SyncRejects.lua"]
ALL_LUA = sorted(p.name for p in PLUGIN_DIR.glob("*.lua"))

PENDING_PATH = "/api/v1/lightroom/pending-rejects"
ACK_PATH = "/api/v1/lightroom/ack-rejects"


def read_text(name: str) -> str:
    return (PLUGIN_DIR / name).read_text(encoding="utf-8")


# --------------------------------------------------------------------------- Lua lexing

_LONG_OPEN = re.compile(r"\[(=*)\[")


def strip_lua(src: str) -> str:
    """Return ``src`` with comments removed and string literals replaced by ``""``.

    Newlines are kept so that positions stay roughly meaningful.
    """
    out: list[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if src.startswith("--", i):
            m = _LONG_OPEN.match(src, i + 2)
            if m:
                close = "]" + m.group(1) + "]"
                end = src.find(close, m.end())
                if end < 0:
                    raise ValueError(f"unterminated long comment at {i}")
                out.append("\n" * src.count("\n", i, end))
                i = end + len(close)
            else:
                end = src.find("\n", i)
                i = n if end < 0 else end
            continue
        m = _LONG_OPEN.match(src, i) if c == "[" else None
        if m:
            close = "]" + m.group(1) + "]"
            end = src.find(close, m.end())
            if end < 0:
                raise ValueError(f"unterminated long string at {i}")
            out.append('""' + "\n" * src.count("\n", i, end))
            i = end + len(close)
            continue
        if c in "\"'":
            j = i + 1
            while j < n and src[j] != c:
                if src[j] == "\n":
                    raise ValueError(f"newline in short string at {i}")
                j += 2 if src[j] == "\\" else 1
            if j >= n:
                raise ValueError(f"unterminated string at {i}")
            out.append('""')
            i = j + 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


def string_literals(src: str) -> list[str]:
    """Contents of the short string literals in ``src`` (escapes left as written)."""
    code_and_strings = re.sub(r"--\[(=*)\[.*?\]\1\]", "", src, flags=re.S)
    code_and_strings = re.sub(r"--[^\n]*", "", code_and_strings)
    pat = r'"((?:[^"\\\n]|\\.)*)"|\'((?:[^\'\\\n]|\\.)*)\''
    return [a or b for a, b in re.findall(pat, code_and_strings)]


_BLOCK_KEYWORDS = re.compile(r"(?<![\w.:])(function|if|do|for|while|repeat|end|until)\b")


def check_blocks(code: str) -> None:
    """Raise AssertionError unless block keywords nest properly."""
    stack: list[str] = []
    pending_do = 0  # `for` / `while` own the next `do`
    for m in _BLOCK_KEYWORDS.finditer(code):
        kw = m.group(1)
        if kw in ("function", "if", "repeat"):
            stack.append(kw)
        elif kw in ("for", "while"):
            stack.append(kw)
            pending_do += 1
        elif kw == "do":
            if pending_do:
                pending_do -= 1
            else:
                stack.append("do")
        elif kw == "end":
            assert stack and stack[-1] != "repeat", f"unexpected 'end' at {m.start()}"
            stack.pop()
        elif kw == "until":
            assert stack and stack[-1] == "repeat", f"unexpected 'until' at {m.start()}"
            stack.pop()
    assert not stack, f"unclosed blocks: {stack}"
    assert pending_do == 0, "for/while without do"


def check_brackets(code: str) -> None:
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    for pos, c in enumerate(code):
        if c in "([{":
            stack.append(c)
        elif c in pairs:
            assert stack and stack[-1] == pairs[c], f"unbalanced {c!r} at {pos}"
            stack.pop()
    assert not stack, f"unclosed brackets: {stack}"


def test_lexer_helpers_catch_mistakes() -> None:
    check_blocks(strip_lua('for i = 1, 3 do if x then y() end end\nlocal s = "end ]]"'))
    check_blocks(strip_lua("while true do repeat x = x + 1 until x > 3 end -- end"))
    check_blocks(strip_lua("--[==[ function ]==]\nlocal t = [[ if ]]"))
    with pytest.raises(AssertionError):
        check_blocks(strip_lua("function f() if x then end"))
    with pytest.raises(AssertionError):
        check_blocks(strip_lua("if x then end end"))
    with pytest.raises(AssertionError):
        check_brackets(strip_lua("f({ a = 1 )}"))
    check_brackets(strip_lua('f({ a = "(" })'))


# --------------------------------------------------------------------------- files

def test_plugin_files_exist() -> None:
    assert PLUGIN_DIR.is_dir()
    for name in REQUIRED_LUA + ["README.md"]:
        assert (PLUGIN_DIR / name).is_file(), name


@pytest.mark.parametrize("name", ALL_LUA + ["README.md"])
def test_utf8_without_bom(name: str) -> None:
    raw = (PLUGIN_DIR / name).read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), f"{name} has a UTF-8 BOM"
    raw.decode("utf-8")  # raises on invalid UTF-8


@pytest.mark.parametrize("name", ALL_LUA)
def test_lua_blocks_and_brackets_balanced(name: str) -> None:
    code = strip_lua(read_text(name))
    check_blocks(code)
    check_brackets(code)


@pytest.mark.parametrize("name", ALL_LUA)
def test_lua51_compatible(name: str) -> None:
    """Lightroom runs Lua 5.1: no goto, integer division, bit operators or utf8 library."""
    code = strip_lua(read_text(name))
    assert not re.search(r"\bgoto\b|::\w+::", code)
    assert "//" not in code
    assert not re.search(r"<<|>>|&|\||~(?!=)", code)
    assert not re.search(r"\butf8\.", code)
    for lit in string_literals(read_text(name)):
        assert "\\u{" not in lit and "\\z" not in lit, lit


@pytest.mark.parametrize("name", ALL_LUA)
def test_required_modules_exist(name: str) -> None:
    code = read_text(name)
    for module in re.findall(r"\brequire\s*\(?\s*[\"'](\w+)[\"']", code):
        assert (PLUGIN_DIR / f"{module}.lua").is_file(), f"{name} requires missing {module}.lua"
    for module in re.findall(r"\bimport\s*\(?\s*[\"'](\w+)[\"']", code):
        assert module.startswith("Lr"), f"{name} imports non-SDK module {module}"


@pytest.mark.parametrize("name", ALL_LUA)
def test_never_deletes_or_writes_files(name: str) -> None:
    code = strip_lua(read_text(name))
    forbidden = (
        r"\bos\.(remove|rename|execute)\b",
        r"\bio\.(open|popen|output|write)\b",
        r"\bLrFileUtils\b",
        r"\bLrTasks\.execute\b",
        r"moveToTrash",
        r"saveMetadata",  # would write XMP beside the RAW / into the DNG
        r"(?i)delete",
    )
    for pattern in forbidden:
        assert not re.search(pattern, code), f"{name} matches forbidden {pattern!r}"


# --------------------------------------------------------------------------- content

def test_info_manifest() -> None:
    code = read_text("Info.lua")
    assert re.search(r"\bLrSdkVersion\s*=\s*11\.0\b", code)
    assert re.search(r"\bLrSdkMinimumVersion\s*=\s*10\.0\b", code)
    assert re.search(r'\bLrToolkitIdentifier\s*=\s*"local\.rawselect\.bridge"', code)
    assert re.search(r'\bLrPluginName\s*=\s*"RawSelect 废片同步桥接"', code)
    assert re.search(r'\bLrPluginInfoProvider\s*=\s*"PluginInfoProvider\.lua"', code)
    ver_pat = r"\bVERSION\s*=\s*\{\s*major\s*=\s*13\s*,\s*minor\s*=\s*0\s*,\s*revision\s*=\s*0\s*\}"
    assert re.search(ver_pat, code)
    menu = re.search(
        r'\bLrLibraryMenuItems\s*=\s*\{\s*\{\s*'
        r'title\s*=\s*"同步确认废片（标黑旗 X 并归入 AI_Rejects）"\s*,'
        r'\s*file\s*=\s*"SyncRejects\.lua"',
        code,
    )
    assert menu, "LrLibraryMenuItems entry missing"
    for referenced in re.findall(r'"(\w+\.lua)"', code):
        assert (PLUGIN_DIR / referenced).is_file(), referenced


def test_sync_uses_exact_api_paths() -> None:
    literals = string_literals(read_text("SyncRejects.lua"))
    assert PENDING_PATH in literals
    assert ACK_PATH in literals
    for name in ALL_LUA:
        for lit in string_literals(read_text(name)):
            if "/api/" in lit:
                assert lit in (PENDING_PATH, ACK_PATH), f"{name}: unexpected API path {lit!r}"


def test_sync_flow() -> None:
    code = read_text("SyncRejects.lua")
    stripped = strip_lua(code)
    for needle in (
        "LrTasks.startAsyncTask",
        "LrHttp.get",
        "LrHttp.post",
        "LrApplication.activeCatalog()",
        "catalog:findPhotoByPath(",
        "LrProgressScope",
        "LrDialogs.message",
        "collection:addPhotos(",
    ):
        assert needle in stripped, needle
    assert 'catalog:withWriteAccessDo("RawSelect 标记废片黑旗"' in code
    assert 'photo:setRawMetadata("pickStatus", -1)' in code
    assert 'COLLECTION_NAME = "AI_Rejects"' in code
    assert "catalog:createCollection(COLLECTION_NAME, nil, true)" in code
    assert '{ ids = ids }' in code
    # the flags are written before the server is told they are done
    assert stripped.index("withWriteAccessDo") < stripped.index("ackRejects(base, ackIds)")
    # the reminder names both platforms' delete shortcut
    assert "Ctrl+Backspace" in code and "Cmd+Delete" in code


def test_prefs_defaults_and_panel() -> None:
    prefs = read_text("Prefs.lua")
    assert '"http://192.168.2.33:8780"' in prefs
    assert '"P:\\\\DSLR"' in prefs  # Lua source spelling of P:\DSLR
    assert '"/Volumes/Pictures/DSLR"' in prefs
    assert "LrPrefs.prefsForPlugin()" in prefs
    panel = read_text("PluginInfoProvider.lua")
    assert "sectionsForTopOfDialog = sectionsForTopOfDialog" in panel
    assert 'bind "serverUrl"' in panel
    assert 'bind "localDslrRoot"' in panel
    assert "bind_to_object = prefs" in panel


# --------------------------------------------------------------------------- execution (optional)

@pytest.fixture(scope="module")
def lua():
    lupa = pytest.importorskip("lupa")
    try:
        from lupa import lua51 as runtime_module  # closest to Lightroom's Lua
    except ImportError:
        runtime_module = lupa
    rt = runtime_module.LuaRuntime(unpack_returned_tuples=True)
    plugin = str(PLUGIN_DIR).replace("\\", "/")
    rt.execute(f'package.path = "{plugin}/?.lua;" .. package.path')
    rt.execute("function import(name) return {} end")
    return rt


def test_json_roundtrip(lua) -> None:
    src = '[{"id":1,"photo_id":42,"target_rel_path":"2025\\/2025-05-17\\/_NJS0001.DNG"}]'
    fields = lua.eval(
        'function(s) local v = require("Json").decode(s)[1]; '
        "return v.id, v.photo_id, v.target_rel_path end"
    )
    assert fields(src) == (1, 42, "2025/2025-05-17/_NJS0001.DNG")
    text = lua.eval('function(s) return require("Json").decode(s) end')
    assert text('"\\u5e9f\\u7247 \\"q\\" \\\\ \\ud83d\\udcf7"') == '废片 "q" \\ 📷'
    assert text('"中文直写"') == "中文直写"
    encode_ids = lua.eval(
        'function() return require("Json").encode({ ids = { 1, 2, 30000000000 } }) end'
    )
    assert encode_ids() == '{"ids":[1,2,30000000000]}'
    misc = lua.eval(
        "function() local J = require 'Json'; "
        'return J.encode(J.decode(\'{"a":[true,false,-1.5e2,[],{}]}\')) end'
    )
    assert misc() == '{"a":[true,false,-150,[],[]]}'
    enc_str = lua.eval('function() return require("Json").encode("a\\"b\\\\c\\n\\1") end')
    assert enc_str() == '"a\\"b\\\\c\\n\\u0001"'
    bad = lua.eval('function(s) return pcall(require("Json").decode, s) end')
    for broken in ('[1,', '{"a" 1}', '"open', "[1] x", "nul"):
        ok, _ = bad(broken)
        assert not ok, broken


def test_reject_paths(lua) -> None:
    join = lua.eval('function(r, p, w) return require("RejectPaths").join(r, p, w) end')
    expected_win = "P:\\DSLR\\2025\\2025-05-17\\_NJS0001.DNG"
    assert join("P:\\DSLR", "2025/2025-05-17/_NJS0001.DNG", False) == expected_win
    assert join("P:\\DSLR\\", "2025/a.ARW", False) == "P:\\DSLR\\2025\\a.ARW"
    expected_mac = "/Volumes/Pictures/DSLR/2025/a.ARW"
    assert join("/Volumes/Pictures/DSLR/", "/2025/a.ARW", False) == expected_mac
    assert join("/Volumes/Pictures/DSLR", "2025/../../etc/x", False) is None
    assert join("/Volumes/Pictures/DSLR", "", False) is None
    cands = lua.eval(
        'function(p) local t = require("RejectPaths").candidates(p); '
        'return table.concat(t, "|") end'
    )
    assert cands("P:\\DSLR\\2025\\_NJS0001.DNG").split("|") == [
        "P:\\DSLR\\2025\\_NJS0001.DNG",
        "P:\\DSLR\\2025\\_NJS0001.dng",
        "P:\\DSLR\\2025\\_NJS0001.ARW",
        "P:\\DSLR\\2025\\_NJS0001.arw",
    ]
    assert cands("/x/a.arw").split("|") == ["/x/a.arw", "/x/a.ARW"]
