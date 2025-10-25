# from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os
import time


load_dotenv()




llm = HuggingFacePipeline.from_model_id(
    # model_id="meta-llama/Llama-3.1-8B-Instruct",
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs=dict(
        max_new_tokens=50,
        temperature=0.1,
    )
)

model = ChatHuggingFace(llm=llm)

template1 = PromptTemplate(
    template="write a detailed report on {topic}",
    input_variables=["topic"],
)

template2 = PromptTemplate(
    template="write a summary on the text.\n{text}",
    input_variables=["text"],
)


start_time = time.process_time()
# prompt1 = template1.invoke({"topic": "blackhole"})

# result = model.invoke(prompt1)

# print(result.content)
# print("\n\n-------------------")
# prompt2 = template2.invoke({"text": result.content})

# result = model.invoke(prompt2)

# print(result.content)


parser = StrOutputParser()

chain = template1 | model | parser | template2 | model | parser
result = chain.invoke({"topic": "blackhole"})
print(result)

end_time = time.process_time()
print(f"Time taken: {end_time - start_time} seconds")



# result = model.invoke("what is a tokenizer?")
# print(result)


