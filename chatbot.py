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
print(f"director: {directory}")
print(f"file dir: {directory.glob("*.csv")}")
csv_files = list(directory.glob("*.csv"))

try:
    for filename in directory.glob("*.csv"):
        df = pd.read_csv(filename)
        print(f"Loaded {filename}")
        print(f"Columns: {df.columns.tolist()}")
        print(f"First few rows:\n{df.head()}")
        print(f"Total rows: {len(df)}")
        dataframes.append(df)
        loaded_names.append(filename)

except Exception as e:
    print(f"\nERROR loading files: {e}")
    sys.exit()

# Start Chat
if api_key:
    print(f"API key present")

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
    system_prompt = "Respond based on dataframes" # SystemMessage

    # generate query
    user_query = "due date of credit card ?" # HumanMessage

    final_query = system_prompt + "Question: " + user_query # system-prompt + user-query

    # agent-call
    response = agent.invoke(final_query)
    print(f"Question: {user_query}")
    print(f"AI response: {response['output']}")

else:
    print(f"Missing API key")
