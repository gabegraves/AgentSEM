"""Host-side Harbor agent. Upload only controller source into the isolated trial."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from harbor.agents.base import BaseAgent

MODULES = [
    "__init__",
    "asic",
    "cone_angle",
    "decisions",
    "episode",
    "gap_particle",
    "mems",
    "metalens",
    "model",
    "optics",
    "pad_crack",
    "particle_find",
    "particle_size",
    "particles",
    "patch_etched",
    "patch_unetched",
    "practice",
    "practice_trial",
    "replay",
    "server",
    "stream",
    "track_crack",
    "track_short",
]


class ControllerAgent(BaseAgent):
    @staticmethod
    def name():
        return "sem-controller"

    def version(self):
        return "1"

    async def setup(self, environment):
        src = Path(__file__).parent
        self.logs_dir.mkdir(exist_ok=True, parents=True)
        hashes = {}
        with TemporaryDirectory() as temp:
            package = Path(temp) / "agentsem"
            package.mkdir()
            for module in MODULES:
                path = src / f"{module}.py"
                data = path.read_bytes()
                hashes[path.name] = sha256(data).hexdigest()
                copy = package / path.name
                copy.write_bytes(data)
                copy.chmod(0o644)
            package.chmod(0o755)
            await environment.upload_dir(Path(temp), "/app")
        (self.logs_dir / "controller.json").write_text(json.dumps(hashes, indent=2))

    async def run(self, instruction, environment, context):
        result = await environment.exec(
            command="cd /app && /opt/agent-venv/bin/python -B -m agentsem.practice_trial",
            timeout_sec=2350,
        )
        (self.logs_dir / "controller.log").write_text(
            (result.stdout or "") + (result.stderr or "")
        )
        if result.return_code:
            raise RuntimeError(
                f"Controller exited {result.return_code}, see controller.log"
            )
