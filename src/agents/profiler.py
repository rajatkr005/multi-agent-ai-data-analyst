import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from services.llm import get_llm

def data_profiler_agent(df:pd.DataFrame):
    # generate dataset imformation
    profile = {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_summary": df.describe().to_dict()
    }

    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are a senior data scientist.
            Analyze the provided dataset profile.
            
            Identify:
            1. Dataset structure
            2. Important columns
            3. Data quality issues
            4. Potential buisness insights
            5. Five useful analytical questions

            Never invent statistics.
            Clearly mention limitations."""
        ),
        (
            "human",
            "Dataset profile:\n{profile}"
        )
    ])

    chain = prompt | llm

    response = chain.invoke({
        "profile":str(profile)
    })
    
    return {
        "profile":profile,
        "agent_analysis":response.content
    }


