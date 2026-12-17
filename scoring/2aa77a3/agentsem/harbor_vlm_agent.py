"""Minimal, modality-native Harbor 0.28.0 VLM+bash agent (`VLMSemAgent`).

Provides a single neutral, zero-HarnessTax two-tool loop (`run_bash`, `view_image`)
for apples-to-apples comparisons across frontier models (Astra, Neon, Fable) and
local open-weight vision-language models (e.g. `Inkling-2-Mini-BF16` via vLLM).

Features:
  - Zero host `AGENTS.md` / `CLAUDE.md` leakage (runs strictly inside the Harbor container).
  - Real multimodal micrograph viewing: `view_image` downloads `/app/frames/*.png`
    from the container and injects a base64 `image_url` observation into the VLM turn.
  - Full ATIF v1.6+ `trajectory.json` export in `self.logs_dir / "trajectory.json"`,
    recording `reasoning_content` (frontier summaries or full local `<think>`),
    tool calls, observations, token counts, and (when provided by vLLM) token IDs.
  - Supports reasoning effort (`low`/`medium`/`high`/`xhigh`/`max`) and generous
    `max_tokens` (>=16384 default) so thinking models are never silently truncated.
"""
from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import re
import shlex
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

import httpx
from harbor.agents.base import AgentCapabilities, BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

SYSTEM_PROMPT_TEMPLATE = """\
You are an autonomous electron microscopy scientist operating a scanning electron microscope (SEM) inside a clean Linux workspace (/app).

You have two tools:
1. `run_bash(command)`: execute a shell command inside `/app` (use `sem-brief`, `sem-start`, `sem-schema`, `sem-state`, `sem-set`, `sem-action`, `sem-wait`, `sem-acquire`, `sem-submit`, and Python with numpy/scipy/cv2/PIL for quantitative measurements).
2. `view_image(path)`: visually inspect a PNG image saved inside `/app` (such as `/app/frames/latest_view8.png` or `/app/frames/f001_view8.png`). Always visually inspect key SEM frames before committing to a target or measurement.

Rules:
- Follow the task brief strictly. All values are SI units (metres, radians).
- Watch BOTH clocks and your turn budget: 600 s official server budget, {wall_timeout_sec} s Harbor wall clock, {max_turns} agent turns, 150 writes, and 1 submission only.
- Write short Python calibration and wide low-mag survey scripts early instead of tweaking one knob per turn.
- Require `beam == true` and a fresh `sem-acquire` after your last control or action write before calling `sem-submit`.
- Reserve your final turns for fresh confirmation and submitting your single verified answer with `sem-submit` (or `sem-submit --fresh` to acquire, confirm, and submit in one command).
"""
SYSTEM_PROMPT_V21_ADDENDUM = """\
- Tool calls in one response execute in order: when a `run_bash` command acquires or saves `/app/frames/latest_view8.png` (or a known PNG path), pair `view_image` in the SAME turn to save an entire billed LLM round-trip.
- Submit directly with `sem-submit` when your latest confirmed frame is already fresh (`frame_fresh=true`), or use `sem-submit --fresh` when controls/actions changed since your last acquisition.
"""
SYSTEM_PROMPT_V22_ADDENDUM = """\
- For SEM operations, omit `timeout_sec` to use the 155-second default. Allow up to 240 seconds for multi-frame sweeps. Avoid nested shell timeouts. Flush intermediate results and preserve pipeline failure status (`set -o pipefail`).
- Check the `[optics]` summary in tool outputs (especially after upstream stalls or `503` retries) for transmission (`gunTx`), wobble, beam skirt, probe size, drift, and stigmator state before continuing sweeps or submitting.
"""
SYSTEM_PROMPT = SYSTEM_PROMPT_TEMPLATE.format(wall_timeout_sec=1200, max_turns=60)
_INSTRUCTION_WALL_TIMEOUT_RE = re.compile(
    r"AND\s+\*\*([0-9]+)\s+seconds\*\*\s+total Harbor wall clock",
    re.IGNORECASE,
)

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": "Execute a bash command inside /app in the SEM sandbox container.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run."},
                    "timeout_sec": {
                        "type": "integer",
                        "description": "Command timeout in seconds (default 155, max 240).",
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "view_image",
            "description": "Visually inspect a PNG micrograph saved in the container (e.g., /app/frames/f001_view8.png).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute path to PNG inside container."},
                },
                "required": ["path"],
            },
        },
    },
]


def _iso_now() -> str:
    return datetime.now(UTC).isoformat()


def _truncate(text: str, limit: int = 8000) -> str:
    if len(text) <= limit:
        return text
    return text[: limit // 2] + f"\n...[truncated {len(text) - limit} chars]...\n" + text[-(limit // 2) :]


_PGRP_RUNNER = (
    "import os, signal, subprocess, sys, time\n"
    "t = float(sys.argv[1])\n"
    "cmd = sys.argv[2]\n"
    "p = subprocess.Popen(['bash', '-lc', cmd], start_new_session=True)\n"
    "rc = 0\n"
    "try:\n"
    "    rc = p.wait(timeout=t)\n"
    "except subprocess.TimeoutExpired:\n"
    "    try:\n"
    "        os.killpg(p.pid, signal.SIGTERM)\n"
    "    except ProcessLookupError:\n"
    "        pass\n"
    "    try:\n"
    "        p.wait(timeout=5)\n"
    "        rc = 124\n"
    "    except subprocess.TimeoutExpired:\n"
    "        try:\n"
    "            os.killpg(p.pid, signal.SIGKILL)\n"
    "        except ProcessLookupError:\n"
    "            pass\n"
    "        p.wait()\n"
    "        rc = 137\n"
    "finally:\n"
    "    try:\n"
    "        os.killpg(p.pid, signal.SIGTERM)\n"
    "        time.sleep(0.15)\n"
    "        os.killpg(p.pid, signal.SIGKILL)\n"
    "    except ProcessLookupError:\n"
    "        pass\n"
    "sys.exit(rc)\n"
)


def _wrap_pgrp_command(cmd: str, timeout: int) -> str:
    return f"python3 -c {shlex.quote(_PGRP_RUNNER)} {int(timeout)} {shlex.quote(cmd)}"


class VLMSemAgent(BaseAgent):
    """Neutral multimodal tool-calling Harbor agent for frontier & local VLM SEM benchmarks."""

    capabilities: ClassVar[AgentCapabilities] = AgentCapabilities(
        atif=True,
        base_url=True,
        reasoning_effort=True,
    )
    _RETRYABLE_HTTP_STATUS: ClassVar[frozenset[int]] = frozenset({429, 500, 502, 503, 504, 520, 522, 524, 529})
    _RETRY_BACKOFF_S: ClassVar[tuple[float, ...]] = (2.0, 4.0, 8.0, 16.0)

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        base_url: str | None = None,
        api_base: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        reasoning_effort: str | None = None,
        max_turns: int = 60,
        max_tokens: int = 16384,
        temperature: float | None = None,
        collect_token_ids: bool = False,
        allow_images: bool = True,
        transport: str = "openai_http",
        image_format: str = "chat",
        request_timeout_sec: float = 300.0,
        wall_timeout_sec: float | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        self.api_base = (base_url or api_base or os.environ.get("SEM_AGENT_API_BASE") or "http://127.0.0.1:8262/v1").rstrip("/")
        self.api_key_env = api_key_env
        self.reasoning_effort = reasoning_effort
        self.max_turns = int(max_turns)
        self.max_tokens = int(max_tokens)
        self.temperature = temperature
        self.collect_token_ids = bool(collect_token_ids)
        self.allow_images = bool(allow_images)
        self.transport = str(transport)
        self.image_format = image_format
        self.request_timeout_sec = float(request_timeout_sec)
        self._explicit_wall_timeout = wall_timeout_sec is not None
        self.wall_timeout_sec = float(wall_timeout_sec) if wall_timeout_sec is not None else 1200.0

    @staticmethod
    def name() -> str:
        return "vlm-sem-agent"

    def version(self) -> str:
        return "0.1.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        return None

    def _model_id(self) -> str:
        raw = self.model_name or "openai/Inkling-2-Mini-BF16"
        return raw.split("/", 1)[1] if "/" in raw else raw

    def _active_tools(self) -> list[dict[str, Any]]:
        if self.allow_images:
            return TOOLS_SCHEMA
        return [t for t in TOOLS_SCHEMA if (t.get("function") or {}).get("name") != "view_image"]

    def _is_inkling(self) -> bool:
        return "inkling" in self._model_id().lower()

    def _effective_wall_timeout_sec(self, instruction: str = "") -> float:
        if self._explicit_wall_timeout:
            return self.wall_timeout_sec
        m = _INSTRUCTION_WALL_TIMEOUT_RE.search(instruction)
        if m:
            val = float(m.group(1))
            if math.isfinite(val) and val > 0.0:
                return val
        return self.wall_timeout_sec

    def _render_system_prompt(self, instruction: str = "") -> str:
        prompt = SYSTEM_PROMPT_TEMPLATE.format(
            wall_timeout_sec=round(self._effective_wall_timeout_sec(instruction)),
            max_turns=self.max_turns,
        )
        if "import harbor_cli as sem" in instruction:
            prompt += SYSTEM_PROMPT_V21_ADDENDUM
        if "## Command Timeout & Optics Continuity" in instruction:
            prompt += SYSTEM_PROMPT_V22_ADDENDUM
        if not self.allow_images:
            prompt += "\nNote: Direct image viewing is disabled on this text-only endpoint; inspect saved PNGs in `/app/frames/` quantitatively using Python (`numpy`, `scipy`, `cv2`, `PIL`).\n"
        return prompt

    @staticmethod
    def _parse_retry_after(raw: str | None) -> float | None:
        if not raw:
            return None
        try:
            val = float(raw.strip())
        except ValueError:
            return None
        return min(val, 30.0) if (math.isfinite(val) and val > 0.0) else None

    async def _call_llm(self, client: httpx.AsyncClient, messages: list[dict[str, Any]]) -> dict[str, Any]:
        is_inkling = self._is_inkling()
        if self.transport == "litellm":
            import litellm

            model_str = self.model_name or self._model_id()
            kw: dict[str, Any] = {
                "model": model_str,
                "messages": messages,
                "tools": self._active_tools(),
                "tool_choice": "auto",
                "max_tokens": self.max_tokens,
                "timeout": self.request_timeout_sec,
                "num_retries": 4,
            }
            if not is_inkling:
                kw["parallel_tool_calls"] = True
            if model_str.lower().startswith("anthropic/"):
                kw["cache_control"] = {"type": "ephemeral"}
            if self.temperature is not None:
                kw["temperature"] = self.temperature
            if self.reasoning_effort:
                kw["reasoning_effort"] = self.reasoning_effort
            api_key = os.environ.get(self.api_key_env)
            if api_key:
                kw["api_key"] = api_key
            res = await litellm.acompletion(**kw)
            return res.model_dump() if hasattr(res, "model_dump") else dict(res)

        payload: dict[str, Any] = {
            "model": self._model_id(),
            "messages": messages,
            "tools": self._active_tools(),
            "tool_choice": "auto",
            "max_tokens": self.max_tokens,
        }
        if not is_inkling:
            payload["parallel_tool_calls"] = True
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.reasoning_effort:
            if is_inkling:
                payload["chat_template_kwargs"] = {"reasoning_effort": self.reasoning_effort}
            else:
                payload["reasoning_effort"] = self.reasoning_effort
        if is_inkling:
            payload["skip_special_tokens"] = False
        if self.collect_token_ids:
            payload["logprobs"] = True
            payload["return_token_ids"] = True

        max_retries = len(self._RETRY_BACKOFF_S)
        for attempt in range(max_retries + 1):
            try:
                r = await client.post(
                    f"{self.api_base}/chat/completions",
                    json=payload,
                    timeout=self.request_timeout_sec,
                )
            except httpx.TransportError as exc:
                if attempt < max_retries:
                    await asyncio.sleep(self._RETRY_BACKOFF_S[attempt])
                    continue
                raise RuntimeError(f"LLM transport error from {self.api_base}: {exc}") from exc

            if (r.status_code in self._RETRYABLE_HTTP_STATUS or r.status_code >= 500) and attempt < max_retries:
                ra = self._parse_retry_after(r.headers.get("retry-after"))
                await asyncio.sleep(ra if ra is not None else self._RETRY_BACKOFF_S[attempt])
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"LLM HTTP {r.status_code} from {self.api_base}: {r.text[:500]}")
            return r.json()
        raise RuntimeError(f"LLM request exhausted retries at {self.api_base}")

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        api_key = os.environ.get(self.api_key_env) or os.environ.get("OPENAI_API_KEY") or "local-vllm"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

        self.logs_dir.mkdir(parents=True, exist_ok=True)
        frames_out = self.logs_dir / "viewed_frames"
        frames_out.mkdir(parents=True, exist_ok=True)

        sys_prompt = self._render_system_prompt(instruction)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": instruction},
        ]

        atif_steps: list[dict[str, Any]] = [
            {"step_id": 1, "timestamp": _iso_now(), "source": "system", "message": sys_prompt},
            {"step_id": 2, "timestamp": _iso_now(), "source": "user", "message": instruction},
        ]
        step_id = 2
        total_in = 0
        total_out = 0
        total_cache = 0
        total_reasoning = 0
        length_truncations = 0
        viewed_count = 0
        turns_used = 0
        run_start = time.monotonic()
        effective_wall_timeout_sec = self._effective_wall_timeout_sec(instruction)
        last_server_time_s: float | None = None
        last_server_sync_mono: float | None = None
        last_writes_used: int | None = None
        last_pending_write: bool | None = None
        last_frame_idx: int = 0
        last_optics: dict[str, Any] | None = None
        submitted_seen = False

        def _update_budget_from_output(text: str) -> None:
            nonlocal last_server_time_s, last_server_sync_mono, last_writes_used, submitted_seen
            if '"submitted": true' in text:
                submitted_seen = True
            for key in ('"time_used":', '"actions_used":'):
                idx = text.rfind(key)
                if idx == -1:
                    continue
                tail = text[idx + len(key) :].lstrip()
                num = []
                for ch in tail:
                    if ch in "0123456789.-+eE":
                        num.append(ch)
                    else:
                        break
                if num:
                    try:
                        val = float("".join(num))
                        if key == '"time_used":':
                            last_server_time_s = val
                            last_server_sync_mono = time.monotonic()
                        else:
                            last_writes_used = int(val)
                    except ValueError:
                        pass

        def _budget_footer(turn_idx: int) -> str:
            now = time.monotonic()
            wall_left = max(0.0, effective_wall_timeout_sec - (now - run_start))
            srv_str = f"{last_server_time_s:.1f}/600s" if last_server_time_s is not None else "unknown/600s"
            age_s = (now - last_server_sync_mono) if last_server_sync_mono is not None else 0.0
            est_srv_s = (last_server_time_s + age_s) if last_server_time_s is not None else None
            age_str = (
                f" est_server~{min(600.0, est_srv_s):.0f}s(stale+{age_s:.0f}s)"
                if (est_srv_s is not None and age_s >= 10.0)
                else ""
            )
            wr_str = f"{last_writes_used}/150" if last_writes_used is not None else "unknown/150"
            frame_is_fresh: bool | None = (
                (not last_pending_write and last_frame_idx >= 1)
                if last_pending_write is not None
                else None
            )
            fresh_str = f" frame_fresh={str(frame_is_fresh).lower()}" if frame_is_fresh is not None else ""
            turns_left = max(0, self.max_turns - turn_idx)
            urgent_reasons: list[str] = []
            warn_reasons: list[str] = []
            if not submitted_seen:
                if last_server_time_s is not None:
                    if last_server_time_s >= 510.0:
                        urgent_reasons.append(f"server_time={last_server_time_s:.0f}/600s")
                    elif est_srv_s is not None and age_s >= 10.0 and est_srv_s >= 525.0:
                        urgent_reasons.append(f"est_server_time~{min(600.0, est_srv_s):.0f}/600s")
                    elif last_server_time_s >= 450.0:
                        rem = max(0.0, 600.0 - last_server_time_s)
                        pace = f", ~{last_server_time_s / max(1, turn_idx):.0f}s/turn"
                        warn_reasons.append(f"server_time_left={rem:.0f}s{pace}")
                if last_writes_used is not None:
                    writes_left = max(0, 150 - last_writes_used)
                    if writes_left <= 8:
                        urgent_reasons.append(f"writes_left={writes_left}")
                    elif writes_left <= 20:
                        warn_reasons.append(f"writes_left={writes_left}")
                if turns_left <= 4:
                    urgent_reasons.append(f"turns_left={turns_left}")
                elif turns_left <= 8:
                    warn_reasons.append(f"turns_left={turns_left}")
                if wall_left <= 90.0:
                    urgent_reasons.append(f"harbor_wall_left={wall_left:.0f}s")
            if urgent_reasons:
                if frame_is_fresh is True:
                    finish_tip = "latest frame is already fresh—submit verified answer directly with `sem-submit` (or `sem-submit --fresh` if you still change controls)!"
                else:
                    finish_tip = "finish NOW in one command with `sem-submit --fresh` (or fresh `sem-acquire` + `sem-submit`)!"
                alert = f" | URGENT ({', '.join(urgent_reasons)}): {finish_tip}"
            elif warn_reasons:
                alert = (
                    f" | BUDGET_WARNING ({', '.join(warn_reasons)}): wrap up verification and submit once confirmed "
                    "(`sem-submit` if frame_fresh=true, else `sem-submit --fresh`)."
                )
            else:
                alert = ""
            optics_line = ""
            if isinstance(last_optics, dict) and last_frame_idx >= 1:
                parts: list[str] = []
                gtx = last_optics.get("gun_tx")
                if isinstance(gtx, (int, float)) and not isinstance(gtx, bool):
                    parts.append(f"gunTx={gtx * 100.0:.1f}%")
                wob = last_optics.get("wobble_px")
                if isinstance(wob, (int, float)) and not isinstance(wob, bool):
                    parts.append(f"wobble={wob:.1f}px")
                sx, sy = last_optics.get("stigX"), last_optics.get("stigY")
                if isinstance(sx, (int, float)) and not isinstance(sx, bool) and isinstance(sy, (int, float)) and not isinstance(sy, bool):
                    parts.append(f"stig=({sx:.2f},{sy:.2f})")
                skirt = last_optics.get("beam_skirt_pct")
                if isinstance(skirt, (int, float)) and not isinstance(skirt, bool):
                    parts.append(f"skirt={skirt:.0f}%")
                probe = last_optics.get("probe_nm")
                if isinstance(probe, (int, float)) and not isinstance(probe, bool):
                    parts.append(f"probe={probe:.1f}nm")
                drift_m = last_optics.get("charge_drift_m")
                if isinstance(drift_m, (int, float)) and not isinstance(drift_m, bool):
                    d_str = f"{drift_m * 1e6:.2f}um" if drift_m >= 1e-6 else f"{drift_m * 1e9:.0f}nm"
                    parts.append(f"drift={d_str}")
                spot = last_optics.get("spot")
                if isinstance(spot, (int, float)) and not isinstance(spot, bool):
                    parts.append(f"spot={spot:g}")
                hv = last_optics.get("hv")
                if isinstance(hv, (int, float)) and not isinstance(hv, bool):
                    parts.append(f"hv={hv / 1000.0:.1f}kV")
                lv = last_optics.get("lowVac")
                pres = last_optics.get("pres")
                if isinstance(lv, bool):
                    if lv and isinstance(pres, (int, float)) and not isinstance(pres, bool):
                        parts.append(f"lowVac=on({pres:.0f}Pa)")
                    else:
                        parts.append(f"lowVac={'on' if lv else 'off'}")
                if parts:
                    o_alert = ""
                    if last_optics.get("gun_tx_collapsed") is True and last_optics.get("beam") is True:
                        pk = last_optics.get("peak_gun_tx")
                        pk_s = f"{pk * 100.0:.0f}%" if isinstance(pk, (int, float)) else "high"
                        cur_s = f"{gtx * 100.0:.1f}%" if isinstance(gtx, (int, float)) else "low"
                        o_alert = f" | OPTICS_ALERT: gunTx dropped ({pk_s} -> {cur_s}); recheck gun tilt/shift & aperture alignment before continuing!"
                    optics_line = f"\n[optics] {' '.join(parts)}{o_alert}"
            return (
                f"\n[budget] turn={turn_idx}/{self.max_turns} server_time={srv_str}{age_str} "
                f"writes={wr_str}{fresh_str} harbor_wall_left={wall_left:.0f}s submitted={str(submitted_seen).lower()}{alert}{optics_line}"
            )

        async def _sync_budget_from_session() -> None:
            nonlocal last_server_time_s, last_server_sync_mono, last_writes_used, last_pending_write, last_frame_idx, last_optics, submitted_seen
            try:
                with tempfile.TemporaryDirectory() as td:
                    sp = Path(td) / "session.json"
                    await environment.download_file("/app/.sem_session.json", sp)
                    data = json.loads(sp.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        if data.get("time_used") is not None:
                            new_t = float(data["time_used"])
                            if data.get("budget_synced_utc") is not None:
                                age_utc = max(0.0, time.time() - float(data["budget_synced_utc"]))
                                last_server_sync_mono = time.monotonic() - age_utc
                            elif last_server_time_s is None or new_t != last_server_time_s:
                                last_server_sync_mono = time.monotonic()
                            last_server_time_s = new_t
                        if data.get("actions_used") is not None:
                            last_writes_used = int(data["actions_used"])
                        if isinstance(data.get("pending_write"), bool):
                            last_pending_write = data["pending_write"]
                        if data.get("frame_idx") is not None:
                            last_frame_idx = int(data["frame_idx"])
                        last_optics = data.get("optics") if isinstance(data.get("optics"), dict) else None
                        if data.get("submitted") is True:
                            submitted_seen = True
            except (OSError, RuntimeError, ValueError, TypeError):
                pass

        async def _load_frames_meta() -> dict[str, Any]:
            try:
                with tempfile.TemporaryDirectory() as td:
                    mp = Path(td) / "meta.json"
                    await environment.download_file("/app/frames/.frames_meta.json", mp)
                    data = json.loads(mp.read_text(encoding="utf-8"))
                    return data if isinstance(data, dict) else {}
            except (OSError, RuntimeError, ValueError):
                return {}

        def _flush_trajectory() -> None:
            final_extra: dict[str, Any] = {}
            if total_reasoning:
                final_extra["total_reasoning_tokens"] = total_reasoning
            if length_truncations:
                final_extra["length_truncations"] = length_truncations
            trajectory = {
                "schema_version": "ATIF-v1.6",
                "session_id": self.session_id or f"vlm-sem-{int(time.time())}",
                "agent": {
                    "name": self.name(),
                    "version": self.version(),
                    "model_name": self._model_id(),
                    "tool_definitions": self._active_tools(),
                    "extra": {
                        "reasoning_effort": self.reasoning_effort,
                        "api_base": self.api_base,
                        "images_viewed": viewed_count,
                    },
                },
                "steps": atif_steps,
                "final_metrics": {
                    "total_prompt_tokens": total_in,
                    "total_completion_tokens": total_out,
                    "total_cached_tokens": total_cache,
                    "total_steps": len(atif_steps),
                    **({"extra": final_extra} if final_extra else {}),
                },
            }
            (self.logs_dir / "trajectory.json").write_text(json.dumps(trajectory, indent=2) + "\n", encoding="utf-8")

        _flush_trajectory()
        try:
            async with httpx.AsyncClient(headers=headers) as client:
                for turn in range(1, self.max_turns + 1):
                    turns_used = turn
                    t0 = time.monotonic()
                    resp = await self._call_llm(client, messages)
                    latency_s = round(time.monotonic() - t0, 3)

                    choice = (resp.get("choices") or [{}])[0]
                    msg = choice.get("message") or {}
                    usage = resp.get("usage") or {}
                    in_tok = int(usage.get("prompt_tokens") or 0)
                    out_tok = int(usage.get("completion_tokens") or 0)
                    prompt_details = usage.get("prompt_tokens_details") or {}
                    cache_tok = int(
                        prompt_details.get("cached_tokens")
                        or usage.get("cache_read_input_tokens")
                        or 0
                    )
                    comp_details = usage.get("completion_tokens_details") or {}
                    reasoning_tok_raw = comp_details.get("reasoning_tokens")
                    reasoning_tok = int(reasoning_tok_raw) if reasoning_tok_raw is not None else None
                    total_in += in_tok
                    total_out += out_tok
                    total_cache += cache_tok
                    if reasoning_tok is not None:
                        total_reasoning += reasoning_tok

                    content = msg.get("content") or ""
                    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or None
                    reasoning_details = msg.get("reasoning_details") or None
                    thinking_blocks = msg.get("thinking_blocks") or None
                    if not reasoning and isinstance(thinking_blocks, list):
                        tb_parts = [b.get("thinking") for b in thinking_blocks if isinstance(b, dict) and b.get("thinking")]
                        if tb_parts:
                            reasoning = "\n".join(str(p) for p in tb_parts)
                    if not reasoning and isinstance(reasoning_details, list):
                        summary_parts = [
                            d.get("text") or d.get("summary")
                            for d in reasoning_details
                            if isinstance(d, dict) and d.get("type") in ("reasoning.summary", "summary_text")
                        ]
                        joined = "\n".join(str(p) for p in summary_parts if p)
                        if joined:
                            reasoning = joined
                    tool_calls = msg.get("tool_calls") or []

                    assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
                    if tool_calls:
                        assistant_msg["tool_calls"] = tool_calls
                    if reasoning and self.transport != "litellm":
                        assistant_msg["reasoning_content"] = reasoning
                    if reasoning_details:
                        assistant_msg["reasoning_details"] = reasoning_details
                    if thinking_blocks:
                        assistant_msg["thinking_blocks"] = thinking_blocks
                    messages.append(assistant_msg)

                    step_id += 1
                    atif_tool_calls = []
                    exec_durations_s: list[float] = []
                    for tc in tool_calls:
                        fn = tc.get("function") or {}
                        try:
                            parsed_args = json.loads(fn.get("arguments") or "{}")
                        except (json.JSONDecodeError, TypeError):
                            parsed_args = {"raw": fn.get("arguments")}
                        atif_tool_calls.append(
                            {
                                "tool_call_id": tc.get("id", f"call_{turn}"),
                                "function_name": fn.get("name", ""),
                                "arguments": parsed_args,
                            }
                        )

                    finish_reason = choice.get("finish_reason")
                    if finish_reason == "length":
                        length_truncations += 1
                    step_extra: dict[str, Any] = {
                        "latency_s": latency_s,
                        "finish_reason": finish_reason,
                    }
                    if reasoning_tok is not None:
                        step_extra["reasoning_tokens"] = reasoning_tok
                    step_metrics: dict[str, Any] = {
                        "prompt_tokens": in_tok,
                        "completion_tokens": out_tok,
                        "cached_tokens": cache_tok,
                        "extra": step_extra,
                    }
                    if "prompt_token_ids" in resp:
                        step_metrics["prompt_token_ids"] = resp["prompt_token_ids"]
                    if "token_ids" in choice:
                        step_metrics["completion_token_ids"] = choice["token_ids"]
                    if self.collect_token_ids and isinstance(choice.get("logprobs"), dict):
                        lp_content = choice["logprobs"].get("content")
                        if isinstance(lp_content, list):
                            step_metrics["logprobs"] = [float(item["logprob"]) for item in lp_content if isinstance(item, dict) and "logprob" in item]

                    obs_results: list[dict[str, Any]] = []
                    pending_image_user_parts: list[dict[str, Any]] = []

                    if not tool_calls:
                        atif_steps.append(
                            {
                                "step_id": step_id,
                                "timestamp": _iso_now(),
                                "source": "agent",
                                "model_name": self._model_id(),
                                "message": content,
                                **({"reasoning_content": reasoning} if reasoning else {}),
                                "metrics": step_metrics,
                            }
                        )
                        _flush_trajectory()
                        if finish_reason == "length" and turn < self.max_turns:
                            messages.append(
                                {
                                    "role": "user",
                                    "content": (
                                        "Your previous response hit the output length limit before invoking a tool. "
                                        "Continue concisely and call a tool now." + _budget_footer(turn)
                                    ),
                                }
                            )
                            continue
                        break

                    # Flush the requested tool call BEFORE execution so interrupted final-turn commands survive
                    pending_step = {
                        "step_id": step_id,
                        "timestamp": _iso_now(),
                        "source": "agent",
                        "model_name": self._model_id(),
                        "message": content,
                        **({"reasoning_content": reasoning} if reasoning else {}),
                        "tool_calls": atif_tool_calls,
                        "observation": {
                            "results": [
                                {"source_call_id": tc["tool_call_id"], "content": "[in_progress]"}
                                for tc in atif_tool_calls
                            ]
                        },
                        "metrics": step_metrics,
                    }
                    atif_steps.append(pending_step)
                    _flush_trajectory()

                    exec_durations_s: list[float] = []
                    for tc in tool_calls:
                        tc_id = tc.get("id", f"call_{turn}")
                        fn = tc.get("function") or {}
                        fn_name = fn.get("name", "")
                        args_error: str | None = None
                        try:
                            parsed = json.loads(fn.get("arguments") or "{}")
                            if not isinstance(parsed, dict):
                                args_error = f"Tool arguments must be a JSON object (got {type(parsed).__name__})"
                                args: dict[str, Any] = {}
                            else:
                                args = parsed
                        except (json.JSONDecodeError, TypeError) as exc:
                            args_error = f"Malformed JSON arguments for {fn_name}: {exc}"
                            args = {}

                        if args_error is not None:
                            out_text = f"ERROR: {args_error}" + _budget_footer(turn)
                            messages.append({"role": "tool", "tool_call_id": tc_id, "content": out_text})
                            obs_results.append({"source_call_id": tc_id, "content": out_text})
                            continue

                        if fn_name == "run_bash":
                            raw_cmd = args.get("command")
                            raw_timeout = args.get("timeout_sec")
                            if not isinstance(raw_cmd, str) or not raw_cmd.strip():
                                out_text = "ERROR: run_bash requires a non-empty string 'command' argument." + _budget_footer(turn)
                                messages.append({"role": "tool", "tool_call_id": tc_id, "content": out_text})
                                obs_results.append({"source_call_id": tc_id, "content": out_text})
                                continue
                            try:
                                if raw_timeout is None:
                                    timeout = 155
                                elif isinstance(raw_timeout, bool):
                                    raise ValueError("boolean not allowed")
                                else:
                                    timeout = min(240, max(5, int(raw_timeout)))
                            except (ValueError, TypeError):
                                out_text = (
                                    f"ERROR: run_bash 'timeout_sec' must be an integer in seconds (got {raw_timeout!r})."
                                    + _budget_footer(turn)
                                )
                                messages.append({"role": "tool", "tool_call_id": tc_id, "content": out_text})
                                obs_results.append({"source_call_id": tc_id, "content": out_text})
                                continue

                            wrapped_cmd = _wrap_pgrp_command(raw_cmd, timeout)
                            t_exec = time.monotonic()
                            try:
                                res = await environment.exec(
                                    wrapped_cmd,
                                    timeout_sec=timeout + 15,
                                )
                                exec_durations_s.append(round(time.monotonic() - t_exec, 3))
                                status_note = ""
                                if res.return_code == 124:
                                    status_note = f"\n[harbor] command timed out after {timeout}s (SIGTERM sent to process group)"
                                elif res.return_code == 137:
                                    status_note = f"\n[harbor] command force-killed after {timeout}s timeout (SIGKILL sent to process group)"
                                raw_out = f"exit_code={res.return_code}\nstdout:\n{res.stdout or ''}\nstderr:\n{res.stderr or ''}{status_note}"
                                _update_budget_from_output(raw_out)
                                await _sync_budget_from_session()
                                out_text = _truncate(raw_out) + _budget_footer(turn)
                            except (RuntimeError, TimeoutError, OSError) as exc:
                                exec_durations_s.append(round(time.monotonic() - t_exec, 3))
                                await _sync_budget_from_session()
                                out_text = f"exit_code=124\nstdout:\n\nstderr:\nCommand execution failed/timed out: {exc}" + _budget_footer(turn)
                            messages.append({"role": "tool", "tool_call_id": tc_id, "content": out_text})
                            obs_results.append({"source_call_id": tc_id, "content": out_text})

                        elif fn_name == "view_image":
                            raw_path_arg = args.get("path")
                            if not isinstance(raw_path_arg, str) or not raw_path_arg.strip():
                                out_text = "ERROR: view_image requires a non-empty string 'path' argument." + _budget_footer(turn)
                                messages.append({"role": "tool", "tool_call_id": tc_id, "content": out_text})
                                obs_results.append({"source_call_id": tc_id, "content": out_text})
                                continue
                            raw_cpath = raw_path_arg.strip()
                            cpath = "/app/frames/latest_view8.png" if raw_cpath in ("latest", "latest_view8.png") else raw_cpath
                            try:
                                meta_all = await _load_frames_meta()
                                with tempfile.TemporaryDirectory() as td:
                                    local_tmp = Path(td) / "img.png"
                                    await environment.download_file(cpath, local_tmp)
                                    raw_png = local_tmp.read_bytes()
                                viewed_count += 1
                                saved = frames_out / f"turn{turn:02d}_img{viewed_count:02d}.png"
                                saved.write_bytes(raw_png)
                                b64 = base64.b64encode(raw_png).decode("ascii")
                                by_path = meta_all.get("by_path") if isinstance(meta_all.get("by_path"), dict) else {}
                                finfo = by_path.get(cpath) or by_path.get(raw_cpath)
                                latest_idx = meta_all.get("latest_frame_index")
                                meta_str = ""
                                if isinstance(finfo, dict):
                                    fidx = finfo.get("frame_index")
                                    fresh_tag = (
                                        f"STALE (viewing frame {fidx}, latest acquired is frame {latest_idx}!)"
                                        if (latest_idx is not None and fidx is not None and int(fidx) < int(latest_idx))
                                        else f"LATEST (frame {fidx}/{latest_idx})"
                                    )
                                    meta_str = (
                                        f" | {fresh_tag} raw_shape={finfo.get('raw_shape')} view8_shape={finfo.get('view8_shape')} "
                                        f"crop={finfo.get('crop')} bin={finfo.get('binning')} pixel_m={finfo.get('pixel_m')} "
                                        f"stage={finfo.get('stage')} gunTx={finfo.get('gun_transmission')}"
                                    )
                                elif latest_idx is not None:
                                    meta_str = f" | latest_acquired_frame={latest_idx}"
                                tool_ack = (
                                    f"Loaded image {cpath} ({len(raw_png)} bytes){meta_str}."
                                    + _budget_footer(turn)
                                )
                                messages.append({"role": "tool", "tool_call_id": tc_id, "content": tool_ack})
                                if self.image_format == "responses":
                                    pending_image_user_parts.append({"type": "input_text", "text": f"Image from {cpath}{meta_str}:"})
                                    pending_image_user_parts.append(
                                        {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"}
                                    )
                                else:
                                    pending_image_user_parts.append({"type": "text", "text": f"Image from {cpath}{meta_str}:"})
                                    pending_image_user_parts.append(
                                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
                                    )
                                obs_results.append(
                                    {
                                        "source_call_id": tc_id,
                                        "content": [
                                            {"type": "text", "text": tool_ack},
                                            {"type": "image", "source": {"media_type": "image/png", "path": f"viewed_frames/{saved.name}"}},
                                        ],
                                    }
                                )
                            except (OSError, RuntimeError, ValueError) as exc:
                                err_txt = f"Failed to read image {cpath}: {exc}" + _budget_footer(turn)
                                messages.append({"role": "tool", "tool_call_id": tc_id, "content": err_txt})
                                obs_results.append({"source_call_id": tc_id, "content": err_txt})
                        else:
                            err_txt = f"Unknown tool: {fn_name}" + _budget_footer(turn)
                            messages.append({"role": "tool", "tool_call_id": tc_id, "content": err_txt})
                            obs_results.append({"source_call_id": tc_id, "content": err_txt})

                    if pending_image_user_parts:
                        messages.append({"role": "user", "content": pending_image_user_parts})

                    if exec_durations_s:
                        step_extra["exec_durations_s"] = exec_durations_s
                        step_extra["exec_total_s"] = round(sum(exec_durations_s), 3)
                    pending_step["observation"] = {"results": obs_results}
                    _flush_trajectory()

                    # Stop promptly if this turn submitted (avoid an extra docker exec on non-submit turns)
                    cmd_blob = " ".join(str(tc.get("arguments") or "") for tc in atif_tool_calls)
                    if submitted_seen or "sem-submit" in cmd_blob or "/submit" in cmd_blob:
                        try:
                            chk = await environment.exec(
                                "test -f /app/.sem_submitted && echo SUBMITTED || true",
                                timeout_sec=30,
                            )
                            if "SUBMITTED" in (chk.stdout or ""):
                                break
                        except (RuntimeError, TimeoutError, OSError):
                            chk = None
        finally:
            context.n_input_tokens = total_in
            context.n_output_tokens = total_out
            context.n_cache_tokens = total_cache
            context.metadata = {
                "api_base": self.api_base,
                "reasoning_effort": self.reasoning_effort,
                "turns_used": turns_used,
                "images_viewed": viewed_count,
            }
            _flush_trajectory()
