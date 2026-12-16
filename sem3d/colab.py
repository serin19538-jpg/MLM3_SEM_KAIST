"""Edit the code from Google Colab and send it to GitHub (a branch + a pull request), without a terminal.

    from sem3d import colab
    colab.setup("홍길동", "gildong@example.com")       # once per Colab session: who the commits are from
    colab.start_branch("gildong/s2-coarse-fix")       # your branch, from the latest main
    # ... edit files in /content/MLM3_SEM_KAIST/sem3d/ (Colab file browser, double-click, Ctrl+S) ...
    colab.reload()                                    # use the edited code without restarting the runtime
    colab.status()                                    # what changed
    colab.push("S2: wider coarse range")              # commit + push your branch, prints the pull-request link

Pushing needs a GitHub token (classic, scope ``public_repo``) in Colab's Secrets as ``GH_TOKEN`` (or typed when
asked). The token is sent as an HTTP header for that one command: it is not written to disk or printed.
``main`` is protected: changes reach it only through a pull request.
"""
from __future__ import annotations

import base64
import os
import subprocess
import sys

from .env import REPO

OWNER_REPO = "serin19538-jpg/MLM3_SEM_KAIST"
PROTECTED = ("main",)


def _git(*args, auth=None, secret=None, check=True) -> str:
    r = subprocess.run(["git", *(auth or []), "-C", str(REPO), *args], capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    if secret:
        out = out.replace(secret, "***")
    if check and r.returncode:
        raise RuntimeError("git %s 실패:\n%s" % (" ".join(args), out))
    return out


def _token() -> str:
    tok = os.environ.get("GH_TOKEN", "")
    if not tok:
        try:
            from google.colab import userdata
            tok = userdata.get("GH_TOKEN") or ""
        except Exception:
            tok = ""
    if not tok:
        from getpass import getpass
        tok = getpass("GitHub 토큰 (classic, public_repo): ").strip()
    if not tok:
        raise RuntimeError("GitHub 토큰이 없어요: Colab 왼쪽 🔑(Secrets)에 GH_TOKEN으로 넣어 주세요")
    return tok


def _auth(tok: str):
    b64 = base64.b64encode(("x-access-token:" + tok).encode()).decode()
    return ["-c", "http.https://github.com/.extraheader=AUTHORIZATION: basic " + b64]


def branch() -> str:
    return _git("rev-parse", "--abbrev-ref", "HEAD")


def setup(name: str, email: str):
    """Who the commits are from (this clone only)."""
    _git("config", "user.name", name)
    _git("config", "user.email", email)
    print("커밋 작성자: %s <%s>" % (name, email))


def start_branch(name: str):
    """Switch to your branch: an existing one from GitHub, or a new one from the latest main.
    Edits not yet committed come along."""
    if name in PROTECTED:
        raise ValueError("'%s'는 보호된 브랜치예요: '<이름>/<주제>' 형식의 새 브랜치를 쓰세요" % name)
    _git("fetch", "-q", "origin")
    local = _git("branch", "--list", name)
    remote = _git("ls-remote", "--heads", "origin", name)
    if local:
        _git("checkout", "-q", name)
    elif remote:
        _git("checkout", "-q", "-b", name, "--track", "origin/" + name)
    else:
        _git("checkout", "-q", "-b", name, "origin/main")
    print("지금 브랜치: %s (%s)" % (branch(), _git("log", "-1", "--format=%h %s")))


def status():
    """Changed files and a short diff."""
    print(_git("status", "-sb"))
    if not _git("status", "--porcelain"):
        print("(커밋하지 않은 수정 없음)")
        return
    d = _git("diff", "--stat")
    if d:
        print(d)
    new = _git("ls-files", "--others", "--exclude-standard")
    if new:
        print("새 파일:", ", ".join(new.split()))


def reload():
    """Re-import sem3d after editing its files. Then run the import cells again (``from sem3d... import ...``)."""
    names = [m for m in sys.modules if m == "sem3d" or m.startswith("sem3d.")]
    for m in names:
        del sys.modules[m]
    import sem3d  # noqa: F401
    print("sem3d 다시 불러옴 (%d개 모듈). import 셀을 다시 실행하세요." % len(names))


def push(message: str):
    """Commit every change (outputs/ is ignored) and push the current branch to GitHub."""
    b = branch()
    if b in PROTECTED or b == "HEAD":
        raise RuntimeError("지금 '%s' 브랜치예요. 먼저 colab.start_branch('<이름>/<주제>')로 자기 브랜치를 만드세요" % b)
    if not _git("config", "user.email", check=False):
        raise RuntimeError("먼저 colab.setup('이름', '이메일')을 실행하세요")
    _git("add", "-A")
    if _git("status", "--porcelain"):
        _git("commit", "-q", "-m", message)
    tok = _token()
    _git("push", "-q", "-u", "origin", b, auth=_auth(tok), secret=tok)
    print("push 완료: %s (%s)" % (b, _git("log", "-1", "--format=%h %s")))
    print("Pull request 만들기: https://github.com/%s/compare/main...%s?expand=1" % (OWNER_REPO, b))
