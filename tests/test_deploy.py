"""자동 배포 시험: scripts/deploy.sh를 가짜 docker · curl로 실제 실행해 (새 커밋을 받고, 헬스체크가 오르면 끝 / 안 오르면 직전 커밋으로 되돌림)
을 확인하고, CI 워크플로의 deploy 잡이 main push + 시험 통과 뒤에만 돌고 비밀 값을 파일에 적지 않는지 확인한다. 서버 · Docker는 쓰지 않는다."""
import os
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "deploy.sh"
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"


def git(cwd, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def make_repos(tmp_path):
    """origin(bare) · 서버 역할 clone(커밋 1개) · origin에 커밋 하나를 더 올림. (prev, new, 서버 경로)를 돌려준다."""
    origin, server, dev = tmp_path / "origin.git", tmp_path / "server", tmp_path / "dev"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True)
    subprocess.run(["git", "clone", "-q", str(origin), str(dev)], check=True, capture_output=True)
    (dev / "a.txt").write_text("1")
    git(dev, "add", "."); git(dev, "commit", "-qm", "one"); git(dev, "push", "-q", "origin", "HEAD:main")
    subprocess.run(["git", "clone", "-q", str(origin), str(server)], check=True, capture_output=True)
    prev = git(server, "rev-parse", "HEAD")
    (dev / "a.txt").write_text("2")
    git(dev, "commit", "-qam", "two"); git(dev, "push", "-q", "origin", "HEAD:main")
    return prev, git(dev, "rev-parse", "HEAD"), server


def run_deploy(tmp_path, server, healthy, via_stdin=False):
    bin_dir, log = tmp_path / "bin", tmp_path / "docker.log"
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / "docker").write_text('#!/bin/sh\necho "$@" >> "$DOCKER_LOG"\n')
    (bin_dir / "curl").write_text('#!/bin/sh\n[ "$HEALTH_OK" = 1 ]\n')
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "DOCKER_LOG": str(log), "HEALTH_OK": "1" if healthy else "0",
           "REPO_DIR": str(server), "HEALTH_TRIES": "2", "HEALTH_WAIT": "0"}
    if via_stdin:                                    # 워크플로가 하는 방식: 서버에 스크립트 파일 없이 표준입력으로 흘려 넣는다
        r = subprocess.run(["bash", "-s"], input=SCRIPT.read_text(encoding="utf-8"), env=env, capture_output=True, text=True)
    else:
        r = subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True)
    return r, (log.read_text().splitlines() if log.exists() else [])


def test_a_healthy_deploy_pulls_the_new_commit_and_rebuilds_with_all_three_compose_files(tmp_path):
    prev, new, server = make_repos(tmp_path)
    r, calls = run_deploy(tmp_path, server, healthy=True)
    assert r.returncode == 0, r.stderr
    assert git(server, "rev-parse", "HEAD") == new
    assert len(calls) == 1
    assert "-f compose.yaml -f compose.prod.yaml -f compose.tracing.yaml" in calls[0]    # 트레이스 덮개가 빠지면 서버 트레이스가 끊긴다
    assert "up -d --build" in calls[0]


def test_a_failed_health_check_rolls_back_to_the_previous_commit_and_fails_the_job(tmp_path):
    prev, new, server = make_repos(tmp_path)
    r, calls = run_deploy(tmp_path, server, healthy=False)
    assert r.returncode != 0                         # 잡이 빨갛게 보여야 알 수 있다
    assert git(server, "rev-parse", "HEAD") == prev
    assert git(server, "rev-parse", "--abbrev-ref", "HEAD") == "main"    # 분리된 HEAD로 남으면 다음 배포가 어긋난다
    assert len(calls) == 2                           # 새 버전 빌드 + 이전 버전 다시 빌드


def test_the_script_also_works_when_streamed_over_stdin_like_the_workflow_does(tmp_path):
    prev, new, server = make_repos(tmp_path)
    r, calls = run_deploy(tmp_path, server, healthy=True, via_stdin=True)
    assert r.returncode == 0, r.stderr
    assert git(server, "rev-parse", "HEAD") == new


def test_a_server_that_diverged_from_origin_is_not_overwritten(tmp_path):
    prev, new, server = make_repos(tmp_path)
    (server / "b.txt").write_text("local")
    git(server, "add", "."); git(server, "commit", "-qm", "local-only")
    local = git(server, "rev-parse", "HEAD")
    r, calls = run_deploy(tmp_path, server, healthy=True)
    assert r.returncode != 0 and calls == []         # 합칠 수 없으면 빌드하지 않고 멈춘다
    assert git(server, "rev-parse", "HEAD") == local


def workflow():
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def test_the_deploy_job_runs_only_after_tests_pass_and_only_for_a_push_to_main():
    job = workflow()["jobs"]["deploy"]
    assert job["needs"] == "test"
    assert "github.event_name == 'push'" in job["if"] and "refs/heads/main" in job["if"]    # PR에서는 서버에 닿지 않는다
    assert job["concurrency"]["cancel-in-progress"] is False                                # 배포 두 개가 겹치거나 중간에 끊기지 않는다


def test_the_deploy_job_takes_its_secrets_from_github_secrets_and_streams_the_script():
    text = WORKFLOW.read_text(encoding="utf-8")
    for name in ("DEPLOY_SSH_KEY", "DEPLOY_HOST", "DEPLOY_USER", "DEPLOY_KNOWN_HOSTS"):
        assert f"secrets.{name}" in text
    assert "scripts/deploy.sh" in text and "bash -s" in text
    assert "StrictHostKeyChecking=yes" in text                                              # 서버 지문을 고정해 둔 값으로만 접속한다
    assert "BEGIN OPENSSH PRIVATE KEY" not in text
    assert "permissions" in workflow()["jobs"]["deploy"] or "permissions" in workflow()     # 토큰 권한을 줄여 둔다
