from strands import Agent, tool
from strands.models import BedrockModel
import boto3
import os
from dotenv import load_dotenv
import argparse

load_dotenv()

region = "us-west-2"
kintai_knowledge_base_id = os.getenv("KINTAI_KNOWLEDGE_BASE_ID")
aws_knowledge_base_id = os.getenv("AWS_KNOWLEDGE_BASE_ID")

bedrock_model = BedrockModel(
    model_id="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    region_name=region,
)

bedrock_agent_runtime = boto3.client(
    "bedrock-agent-runtime",
    region_name=region,
)


@tool
def kintai_rag_assistant(query: str) -> str:
    """
    Handle attendance and time management queries using the attendance system knowledge base.

    This tool searches through attendance policies, time tracking procedures, leave management rules, and work hour regulations.
    Use this when questions involve attendance records, leave requests, overtime policies, or time management procedures.

    Args:
        query: A question about attendance policies, leave management, work hours, overtime rules, or time tracking procedures.
            Examples: "How do I apply for paid leave?", "What is the overtime approval process?", "How do I correct my clock-in time?"

    Returns:
        Raw retrieve response from the attendance system knowledge base containing
        relevant policy documents, procedural guidelines, and attendance-related information
    """
    retrieve_response = bedrock_agent_runtime.retrieve(
        knowledgeBaseId=kintai_knowledge_base_id,
        retrievalQuery={"text": query},
        retrievalConfiguration={
            "vectorSearchConfiguration": {
                "numberOfResults": 10,
            }
        },
    )
    return retrieve_response


@tool
def aws_rag_assistant(query: str) -> str:
    """
    Handle Amazon Bedrock Agent Core technical queries using the Bedrock Agent Core knowledge base.

    This tool searches through Amazon Bedrock Agent Core documentation, including agent architecture, action groups, knowledge base integration, prompt engineering, and orchestration workflows.
    Use this when questions involve Bedrock Agent Core features, implementation patterns, configuration details, or best practices for building AI agents.

    Args:
        query: A technical question about Bedrock Agent Core components, agent configuration, action group setup, knowledge base integration, or agent orchestration.
            Examples: "How do I configure action groups in Bedrock Agent?", "What is the agent orchestration flow?", "How to integrate knowledge bases with Bedrock Agent?"

    Returns:
        Raw retrieve response from the Bedrock Agent Core knowledge base containing
        relevant documentation about agent components, configuration examples, architectural patterns, and implementation best practices
    """
    retrieve_response = bedrock_agent_runtime.retrieve(
        knowledgeBaseId=aws_knowledge_base_id,
        retrievalQuery={"text": query},
        retrievalConfiguration={
            "vectorSearchConfiguration": {
                "numberOfResults": 10,
            }
        },
    )
    return retrieve_response


agent = Agent(model=bedrock_model, tools=[kintai_rag_assistant, aws_rag_assistant])

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG Assistant Agent")
    parser.add_argument("query", type=str, help="質問内容")
    args = parser.parse_args()

    agent(args.query)
