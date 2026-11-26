## Design and Implementation of a Multidocument Retrieval Agent Using LlamaIndex

### AIM:
To design and implement a multidocument retrieval agent using LlamaIndex to extract and synthesize information from multiple research articles, and to evaluate its performance by testing it with diverse queries, analyzing its ability to deliver concise, relevant, and accurate responses.

### PROBLEM STATEMENT:
To develop an intelligent multidocument retrieval agent using LlamaIndex that can retrieve relevant information from multiple research articles and synthesize the retrieved information to generate concise, relevant, and accurate answers to user queries. The system should be capable of handling diverse research-related queries and demonstrate effective document retrieval, reasoning, and information synthesis.

### DESIGN STEPS:

#### STEP 1:
Load and Process Research Documents
- Collect multiple research articles in PDF format.
- Use SimpleDirectoryReader from LlamaIndex to load the documents.
- Extract the text content from all the research articles for further processing.

#### STEP 2:
Create Multidocument Retrieval System
- Generate embeddings for the extracted document content using OpenAI embeddings.
- Create a VectorStoreIndex to store and retrieve relevant document chunks.
- Configure a query engine with the vector index and GPT-4o-mini.
- Test the retrieval system using research-related queries.
  
#### STEP 3:

Build and Evaluate the Retrieval Agent
- Convert the query engine into a retrieval tool using QueryEngineTool.
- Create a ReAct Agent using LlamaIndex.
- Allow the agent to decide when to use the research retrieval tool.
- Test the agent with diverse queries such as main ideas, methodologies, comparisons, and findings.
- Evaluate the generated responses based on relevance, accuracy, conciseness, and ability to synthesize information from multiple documents.

### PROGRAM:

```
# Step 1: Import required libraries

from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex
)
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core.tools import QueryEngineTool
from llama_index.core.agent import ReActAgent

print("Libraries imported successfully!")


# Step 2: Load multiple research articles

documents = SimpleDirectoryReader(
    input_dir="research_articles"
).load_data()

print("Total document objects:", len(documents))


# Step 3: Initialize the embedding model

embed_model = OpenAIEmbedding(
    model="text-embedding-3-small"
)

print("Embedding model initialized successfully!")


# Step 4: Create the vector index

index = VectorStoreIndex.from_documents(
    documents,
    embed_model=embed_model
)

print("Vector index created successfully!")


# Step 5: Initialize the LLM

llm = OpenAI(
    model="gpt-4o-mini",
    temperature=0,
    max_tokens=2048
)

print("LLM initialized successfully!")


# Step 6: Create the query engine

query_engine = index.as_query_engine(
    llm=llm,
    similarity_top_k=5
)

print("Query engine created successfully!")


# Step 7: Create a retrieval tool

research_tool = QueryEngineTool.from_defaults(
    query_engine=query_engine,
    name="research_article_search",
    description=(
        "Searches all research papers loaded into the system and "
        "retrieves relevant information to answer questions about "
        "main ideas, methods, findings, limitations, comparisons, "
        "and conclusions."
    )
)

print("Research retrieval tool created successfully!")


# Step 8: Create the ReAct retrieval agent

agent = ReActAgent.from_tools(
    tools=[research_tool],
    llm=llm,
    verbose=True
)

print("Retrieval agent created successfully!")


# Step 9: Test the multidocument retrieval agent

response = agent.chat(
    "What are the main ideas discussed across all the research papers?"
)

print("\nFinal Answer:")
print(response)
```

### OUTPUT:
<img width="1094" height="561" alt="ex4a" src="https://github.com/user-attachments/assets/d8de6822-09af-41a2-b8d6-f29b7c08aa62" />


### RESULT:
The multidocument retrieval agent was successfully designed and implemented using LlamaIndex. The system successfully loaded multiple research articles, created a vector-based retrieval system, and used a ReAct agent to retrieve and synthesize relevant information from the documents. The agent was able to select the appropriate retrieval tool and generate concise and relevant responses to research-related queries, demonstrating effective multidocument information retrieval and synthesis.
