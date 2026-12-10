"""CrewAI coordination of the three LLM agents. Imported only when discovery.backend = "crewai" (pip install -r
requirements-discovery.txt); nothing else in SkillForge imports CrewAI.

Design: three crewai.Agent objects (curriculum, programmer, critic), each with its own LLM object. That LLM is a
crewai.BaseLLM subclass (ProviderLLM) that forwards every call to our provider (Ollama or the mock), so per-agent model
overrides, generation settings, bounded retries, timeouts and call provenance behave identically with and without CrewAI.
Each workflow step is one crewai Task run by a one-agent sequential Crew. The step ORDER, retry limits, validation,
evaluation, acceptance and library registration stay in deterministic Python (skillforge.discovery.workflow): a
CrewAI-managed autonomous loop or hierarchical manager would let an LLM decide when to stop and what to accept, which the
design forbids. Telemetry is switched off so the run needs no internet."""
import os

for _k in ("CREWAI_DISABLE_TELEMETRY", "CREWAI_DISABLE_TRACKING", "OTEL_SDK_DISABLED", "CREWAI_TESTING"):
    os.environ.setdefault(_k, "true")

from crewai import Agent, BaseLLM, Crew, Process, Task  # noqa: E402  (ImportError here is handled by the CLI)

from skillforge.discovery.agents import ROLE_SPECS  # noqa: E402
from skillforge.discovery.llm import LLMUnavailable  # noqa: E402


def _to_messages(messages):
    if isinstance(messages, str):
        return [{"role": "user", "content": messages}]
    out = []
    for m in messages:
        content = m.get("content", "")
        if isinstance(content, list):                       # multimodal parts: keep the text only
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        out.append({"role": m.get("role", "user"), "content": content})
    return out


class ProviderLLM(BaseLLM):
    """A CrewAI LLM whose completions come from a SkillForge provider."""

    def __init__(self, role, agents):
        s = agents.settings[role]
        super().__init__(model=s["model"] or f"mock/{role}", temperature=s["temperature"])
        object.__setattr__(self, "_sf_role", role)
        object.__setattr__(self, "_sf_agents", agents)
        object.__setattr__(self, "_sf_meta", {})
        object.__setattr__(self, "_sf_options", {})

    def call(self, messages, tools=None, callbacks=None, available_functions=None, from_task=None, from_agent=None, response_model=None):
        return self._sf_agents.invoke(self._sf_role, _to_messages(messages), dict(self._sf_meta), dict(self._sf_options))

    def supports_function_calling(self):
        return False

    def supports_stop_words(self):
        return False

    def get_context_window_size(self):
        return int(self._sf_agents.settings[self._sf_role]["num_ctx"])


class CrewAIBackend:
    name = "crewai"

    def __init__(self, agents, role_specs=None):
        self.agents = agents
        self.specs = role_specs or ROLE_SPECS
        self._llms = {role: ProviderLLM(role, agents) for role in agents.settings}
        self._crew_agents = {
            role: Agent(role=self.specs[role].title, goal=self.specs[role].goal, backstory=self.specs[role].backstory,
                        llm=self._llms[role], allow_delegation=False, verbose=False, max_iter=1, max_retry_limit=0)
            for role in agents.settings}

    def run(self, role, prompt, meta=None, options=None):
        spec = self.specs[role]
        self._llms[role]._sf_meta.clear()
        self._llms[role]._sf_meta.update(meta or {})
        self._llms[role]._sf_options.clear()
        self._llms[role]._sf_options.update(options or {})
        task = Task(description=prompt, expected_output=spec.expected_output, agent=self._crew_agents[role])
        crew = Crew(agents=[self._crew_agents[role]], tasks=[task], process=Process.sequential, verbose=False, memory=False)
        calls_before = len(self.agents.recorder.calls)
        try:
            result = crew.kickoff()
        except LLMUnavailable:
            raise
        except Exception as e:                              # CrewAI may re-wrap provider errors
            failed = [c for c in self.agents.recorder.calls[calls_before:] if not c.get("ok")]
            if failed:
                raise LLMUnavailable(failed[-1]["error"]) from e
            from skillforge.discovery.workflow import BackendError
            raise BackendError(f"CrewAI run failed: {type(e).__name__}: {e}") from e
        return getattr(result, "raw", None) or str(result)
