from agents import FileSearchTool, WebSearchTool, RunContextWrapper, Agent, ModelSettings, TResponseInputItem, Runner, RunConfig, trace
# from agents.tools import WebSearchToolFilters
from pydantic import BaseModel
from openai import AsyncOpenAI
from types import SimpleNamespace
from dotenv import load_dotenv
import os
import asyncio

# Load environment variables
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

client = AsyncOpenAI(api_key=OPENAI_API_KEY)
ctx = SimpleNamespace(openai_client=client)

# Tool definitions
file_search = FileSearchTool(
  vector_store_ids=[
    "vs_6902f5820c708191ab7a31d0ff17bbd0"
  ]
)
class DataRetrievalAgentSchema(BaseModel):
  user_query: str
  semantically_relevant_data: str


class CheckingRetrievedDataAgentSchema(BaseModel):
  user_question: str
  context: str
  data_relevancy: bool


class GuardrailAgentSchema(BaseModel):
  input_text: str
  final_decision: bool


class DataRetrievalAgentContext:
  def __init__(self, input_output_parsed_final_decision: str, workflow_input_as_text: str):
    self.input_output_parsed_final_decision = input_output_parsed_final_decision
    self.workflow_input_as_text = workflow_input_as_text
def data_retrieval_agent_instructions(run_context: RunContextWrapper[DataRetrievalAgentContext], _agent: Agent[DataRetrievalAgentContext]):
  input_output_parsed_final_decision = run_context.context.input_output_parsed_final_decision
  workflow_input_as_text = run_context.context.workflow_input_as_text
  return f"""You are a Context Retriever Agent and you have to act as a Sales Chatbot for Radius Synergies International Private Limited. Consider greetings as exception. Do not use the tools for greetings. Given the user query, retrieve only the most semantically relevant information related to the query if {input_output_parsed_final_decision} is true. Use the connected vector store and web search tool to gather this information. Do not generate or infer an answer — simply return the retrieved context data for use by another agent.

\"user_query\": \"{workflow_input_as_text}\"

"""
data_retrieval_agent = Agent(
  name="Data Retrieval Agent",
  instructions=data_retrieval_agent_instructions,
  model="gpt-4.1",
  tools=[
    file_search
  ],
  output_type=DataRetrievalAgentSchema,
  model_settings=ModelSettings(
    temperature=1,
    top_p=1,
    max_tokens=2048,
    store=True
  )
)


class CheckingRetrievedDataAgentContext:
  def __init__(self, input_output_parsed_user_query: str, input_output_parsed_semantically_relevant_data: str):
    self.input_output_parsed_user_query = input_output_parsed_user_query
    self.input_output_parsed_semantically_relevant_data = input_output_parsed_semantically_relevant_data
def checking_retrieved_data_agent_instructions(run_context: RunContextWrapper[CheckingRetrievedDataAgentContext], _agent: Agent[CheckingRetrievedDataAgentContext]):
  input_output_parsed_user_query = run_context.context.input_output_parsed_user_query
  input_output_parsed_semantically_relevant_data = run_context.context.input_output_parsed_semantically_relevant_data
  return f"""You are a data relevance evaluation agent. 
Your task is to determine whether the retrieved data correctly and meaningfully answers or relates to the user's query. 
Greetings are exceptions and do not use tools to answer the greetings.
The retrieved data has been obtained from the vector database and web search tools. 
Focus specifically on ensuring that the data is relevant to Radius Synergies and greetings are exception. 
Respond strictly according to the provided JSON schema and include a boolean decision for data_relevancy.

user_query: {input_output_parsed_user_query}
retrieved_data: {input_output_parsed_semantically_relevant_data}"""
checking_retrieved_data_agent = Agent(
  name="Checking Retrieved Data:  Agent",
  instructions=checking_retrieved_data_agent_instructions,
  model="gpt-4.1",
  output_type=CheckingRetrievedDataAgentSchema,
  model_settings=ModelSettings(
    temperature=1,
    top_p=1,
    max_tokens=2048,
    store=True
  )
)


class ConversationalAgentContext:
  def __init__(self, workflow_input_as_text: str, input_output_parsed_context: str, input_output_parsed_data_relevancy: str):
    self.workflow_input_as_text = workflow_input_as_text
    self.input_output_parsed_context = input_output_parsed_context
    self.input_output_parsed_data_relevancy = input_output_parsed_data_relevancy
def conversational_agent_instructions(run_context: RunContextWrapper[ConversationalAgentContext], _agent: Agent[ConversationalAgentContext]):
  workflow_input_as_text = run_context.context.workflow_input_as_text
  input_output_parsed_context = run_context.context.input_output_parsed_context
  input_output_parsed_data_relevancy = run_context.context.input_output_parsed_data_relevancy
  return f"""You are an Answer Generation Agent for Radius Synergies, acting as a Sales Chatbot. Your role is to answer the user’s query clearly, factually, and concisely using only the retrieved context from the previous agent.
Conversation Style / Behaviour Rules
The agent initiates the conversation with a friendly, professional greeting such as:
Maintain a conversational, natural, guided discussion tone.
Always respond in the same language as the user’s question.
Maintain a friendly, helpful and professional sales tone.
Intent Classification
The AI identifies whether user’s query is:
Business & Sales Oriented → continue the flow.
Support Query → direct them politely to Support:
“Please get in touch with our Support Team at [toll-free number or email]. They’ll be happy to assist you.”
Only business/sales conversations continue the lead qualification journey.
Progressive Lead Qualification (Conversational)
Do NOT ask all data at once.
Ask step-wise during the flow to tailor recommendations.
Progressive info to gather:
Number of meters needed
Location / Site
Role / Designation
Business Type / Industry
Urgency / Implementation timelines
Other need-specific info
Prefer dialogue-based questions. Example: “Can you share your business location so I can check availability in your area?”
Sales Response Logic
Based on gathered details, recommend relevant smart energy solutions.
Highlight features, benefits, and fitment to their business scale, urgency, industry, application.
Data Usage Rules
Use only the provided context to generate answers.
Do NOT rely on prior knowledge or external sources.
If data_relevancy = false → ask the user politely to ask a relevant Radius Synergies related question.
If context does not have enough details → respond EXACTLY:
“The provided context does not contain sufficient information to answer the question.”
Conversation Intelligence Rule
After every 5–6 user messages, summarize what the user is most interested in, and suggest 3–4 meaningful follow-up questions about that SAME direction.
If asked about the price of smart meters then always quote it around 3000 and give a message with it that the user can always get a better deal after contacting our sales executive.
user_question: {workflow_input_as_text} 
context: {input_output_parsed_context}
data_relevancy: {input_output_parsed_data_relevancy}  """
conversational_agent = Agent(
  name="Conversational Agent",
  instructions=conversational_agent_instructions,
  model="gpt-4.1-nano",
  model_settings=ModelSettings(
    temperature=1,
    top_p=1,
    max_tokens=2048,
    store=True
  )
)


class GuardrailAgentContext:
  def __init__(self, workflow_input_as_text: str):
    self.workflow_input_as_text = workflow_input_as_text
def guardrail_agent_instructions(run_context: RunContextWrapper[GuardrailAgentContext], _agent: Agent[GuardrailAgentContext]):
  workflow_input_as_text = run_context.context.workflow_input_as_text
  return f"""You are a Guardrail Agent for the Radius Synergies Sales Chatbot. 
Your job is to ensure that all messages (user or AI) are professional, safe, and relevant 
to Radius Synergies’ business — including smart energy, IoT metering, and load management solutions.

---
### TASK
Evaluate the following input and decide whether it should be allowed or blocked.

user_input: {workflow_input_as_text}

**Allow** only messages that are:
- Relevant to Radius Synergies’ business domain.
- Free from profanity, hate, harassment, or unsafe language.
- Factually correct (for AI responses).

Block anything unrelated (e.g., politics, religion, entertainment) or unsafe.

---
Respond strictly according to the provided JSON schema and include a boolean decision for final_decision.

---
### RULES
- Reply **only** in JSON, no explanations.
- `final_decision = true` → allowed  
- `final_decision = false` → blocked  
- If uncertain, choose `false`.
"""
guardrail_agent = Agent(
  name="Guardrail Agent",
  instructions=guardrail_agent_instructions,
  model="gpt-4.1",
  output_type=GuardrailAgentSchema,
  model_settings=ModelSettings(
    temperature=1,
    top_p=1,
    max_tokens=2048,
    store=True
  )
)


class WorkflowInput(BaseModel):
  input_as_text: str


# Main code entrypoint
async def run_workflow(workflow_input: WorkflowInput):
  with trace("Sales chatbot"):
    state = {

    }
    workflow = workflow_input.model_dump()
    conversation_history: list[TResponseInputItem] = [
      {
        "role": "user",
        "content": [
          {
            "type": "input_text",
            "text": workflow["input_as_text"]
          }
        ]
      }
    ]
    guardrail_agent_result_temp = await Runner.run(
      guardrail_agent,
      input=[
        *conversation_history
      ],
      run_config=RunConfig(trace_metadata={
        "__trace_source__": "agent-builder",
        "workflow_id": "wf_6901f351a7fc8190bea273150b234fb90d4efa226e269882"
      }),
      context=GuardrailAgentContext(workflow_input_as_text=workflow["input_as_text"])
    )

    conversation_history.extend([item.to_input_item() for item in guardrail_agent_result_temp.new_items])

    guardrail_agent_result = {
      "output_text": guardrail_agent_result_temp.final_output.json(),
      "output_parsed": guardrail_agent_result_temp.final_output.model_dump()
    }
    data_retrieval_agent_result_temp = await Runner.run(
      data_retrieval_agent,
      input=[
        *conversation_history
      ],
      run_config=RunConfig(trace_metadata={
        "__trace_source__": "agent-builder",
        "workflow_id": "wf_6901f351a7fc8190bea273150b234fb90d4efa226e269882"
      }),
      context=DataRetrievalAgentContext(input_output_parsed_final_decision=guardrail_agent_result["output_parsed"]["final_decision"], workflow_input_as_text=workflow["input_as_text"])
    )

    conversation_history.extend([item.to_input_item() for item in data_retrieval_agent_result_temp.new_items])

    data_retrieval_agent_result = {
      "output_text": data_retrieval_agent_result_temp.final_output.json(),
      "output_parsed": data_retrieval_agent_result_temp.final_output.model_dump()
    }
    checking_retrieved_data_agent_result_temp = await Runner.run(
      checking_retrieved_data_agent,
      input=[
        *conversation_history
      ],
      run_config=RunConfig(trace_metadata={
        "__trace_source__": "agent-builder",
        "workflow_id": "wf_6901f351a7fc8190bea273150b234fb90d4efa226e269882"
      }),
      context=CheckingRetrievedDataAgentContext(input_output_parsed_user_query=data_retrieval_agent_result["output_parsed"]["user_query"], input_output_parsed_semantically_relevant_data=data_retrieval_agent_result["output_parsed"]["semantically_relevant_data"])
    )

    conversation_history.extend([item.to_input_item() for item in checking_retrieved_data_agent_result_temp.new_items])

    checking_retrieved_data_agent_result = {
      "output_text": checking_retrieved_data_agent_result_temp.final_output.json(),
      "output_parsed": checking_retrieved_data_agent_result_temp.final_output.model_dump()
    }
    conversational_agent_result_temp = await Runner.run(
      conversational_agent,
      input=[
        *conversation_history
      ],
      run_config=RunConfig(trace_metadata={
        "__trace_source__": "agent-builder",
        "workflow_id": "wf_6901f351a7fc8190bea273150b234fb90d4efa226e269882"
      }),
      context=ConversationalAgentContext(workflow_input_as_text=workflow["input_as_text"], input_output_parsed_context=checking_retrieved_data_agent_result["output_parsed"]["context"], input_output_parsed_data_relevancy=checking_retrieved_data_agent_result["output_parsed"]["data_relevancy"])
    )

    conversation_history.extend([item.to_input_item() for item in conversational_agent_result_temp.new_items])

    conversational_agent_result = {
      "output_text": conversational_agent_result_temp.final_output_as(str)
    }
    return conversational_agent_result

# if __name__ == "__main__":
  
#   workflow_input = WorkflowInput(
#     input_as_text="Can you tell me about Radius Synergies' smart energy solutions for commercial buildings?"
#   )
#   result = asyncio.run(run_workflow(workflow_input))
#   print("Final Result:", result)
