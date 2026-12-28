import os
import sys
from dotenv import load_dotenv
import pandas as pd

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
from pathlib import Path

# Loads variables from .env into os.environ
load_dotenv()
api_key = os.getenv("OPENROUTER_API_KEY")
openrouter_chat_model = os.getenv("OPENROUTER_CHAT_MODEL", 'openrouter/free')

# Load CSV files
dataframes = []
loaded_names = []
directory = Path("sample_csv")
# print(f"director: {directory}")
# print(f"file dir: {directory.glob("*.csv")}")
csv_files = list(directory.glob("*.csv"))

if not csv_files:
    print("No CSV files found in the sample_csv directory. Exiting chat...")
    sys.exit()
print(f"Loading CSV files from {directory}")

try:
    for filename in directory.glob("*.csv"):
        df = pd.read_csv(filename)
        print(f"\tLoaded {filename} successfully with {len(df)} rows")
        # print(f"Columns: {df.columns.tolist()}")
        # print(f"First few rows:\n{df.head()}")
        # print(f"Total rows: {len(df)}")
        dataframes.append(df)
        loaded_names.append(filename)

except Exception as e:
    print(f"\nERROR loading files: {e}")
    sys.exit()

# Start Chat
if api_key:

    # OpenAPI connection
    # ref: https://docs.langchain.com/oss/python/integrations/chat/openai
    llm = ChatOpenAI(
        temperature=0.0, # OPENROUTER_CHAT_MODEL
        model=openrouter_chat_model,   # or a specific ":free" model, see below
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
    )

    # setup agent
    agent = create_pandas_dataframe_agent(
        llm,
        dataframes,
        agent_type="openai-tools",
        allow_dangerous_code=True,
        handle_parsing_errors=True
    )

    # system-prompt
    system_prompt = SystemMessage(content="You are an AI assistant that responds based on the provided dataframes. Use the data to answer questions accurately. Do not make up information.")

    # generate queries until the user exits
    loops = 1
    max_loops = 10
    while loops <= max_loops:

        # Prompt the user for a question and handle exit commands
        # If the user types "exit" or "end", break the loop and exit the chat
        print(f"Type 'exit' or 'end' to quit.")
        user_query = input(f"Question ({loops} of {max_loops}): ").strip()
        if user_query.lower() in {"exit", "end"}:
            print("Exiting chat...")
            break

        # Combine the system prompt and user query to form the final query
        # This ensures the AI has context from the system prompt and the user's question
        # The final query is then passed to the agent for processing
        final_query = system_prompt.content + "Question: " + user_query

        try:
            # The agent processes the final query and generates a response
            response = agent.invoke(final_query)

            # Print the AI's response to the user
            # Include the user's question for context
            print(f"User query: {user_query}")
            print(f"AI response: \n {response['output']}\n\n")
        except Exception as e:
            print(f"Error occurred: {e}")

        # End of the loop iteration, increment loops and check if we should continue
        loops += 1
        if loops == max_loops + 1:
            print("Maximum number of questions reached.")


else:
    print(f"\nMissing API key. Please set the API key in the environment variables. Exiting chat...")
    sys.exit()
