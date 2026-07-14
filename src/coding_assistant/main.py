import asyncio

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.providers.openai import OpenAIProvider
from rich.console import Console
from rich.markdown import Markdown

from coding_assistant.deps import AgentDeps
from coding_assistant.utils import get_env
from coding_assistant.capabilities.file_operations import FileOperations
from coding_assistant.capabilities.reasoning_effort import ReasoningEffort
from coding_assistant.capabilities.skills import Skills


async def run_agent() -> None:
    console = Console()

    console.print("Hello, masterclass!")

    # 1. Configure the provider
    provider = OpenAIProvider(
        base_url=get_env("OPENAI_API_BASE"),
        api_key=get_env("OPENAI_API_KEY"),
    )

    # 2. Configure the model
    model = OpenAIResponsesModel(
        model_name=get_env("MODEL"),
        provider=provider,
    )

    # 3. Create the agent. Attach the model and instructions
    agent = Agent(
        model=model,
        instructions="You are a Python coding assistant. Write clear, correct, and minimal Python code. Explain your reasoning briefly when helpful.",
        deps_type=AgentDeps,
        capabilities=[FileOperations(), ReasoningEffort(), Skills()],
    )
    # 4. Prompt the user for input, run the agent, and print the output
    deps = AgentDeps(console=console)
    message_history: list[ModelMessage] = []

    while True:
        user_input = console.input(">> ")
        result = await agent.run(user_input, message_history=message_history, deps=deps)
        console.print(Markdown(result.output))
        message_history = result.all_messages()


def main() -> None:
    try:
        asyncio.run(run_agent())
    except (EOFError, KeyboardInterrupt):
        pass


if __name__ == "__main__":
    main()