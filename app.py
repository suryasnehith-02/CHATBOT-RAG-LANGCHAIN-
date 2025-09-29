import streamlit as st
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
# MODIFIED: Changed import for local pipeline
from langchain_community.llms import HuggingFacePipeline
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
import os
# ADDED: Imports from the transformers library for local models
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# --- UI Configuration ---
st.set_page_config(page_title="Local Q&A Bot with LangChain", layout="wide")
st.title("📄 Q&A Chatbot with a Local Model")
st.markdown("""
<style>
    .stApp {
        background-color: #f0f2f6;
    }
    .stTextInput>div>div>input {
        border-radius: 20px;
    }
    .stButton>button {
        border-radius: 20px;
        border: 1px solid #4CAF50;
        background-color: #4CAF50;
        color: white;
    }
    .stButton>button:hover {
        background-color: #45a049;
        color: white;
    }
</style>
""", unsafe_allow_html=True)


# --- Sidebar for Context Input ---
with st.sidebar:
    st.header("📚 Provide Context")
    st.info("The application now runs a model locally, so no API key is needed!")
    context_text = st.text_area("Paste your text context here:", height=300, key="context_text")
    submit_context = st.button("Process Context", use_container_width=True)


# --- Caching the Model Loading ---
# This function will be cached, so the model is loaded only once.
@st.cache_resource
def load_llm():
    """Loads the local language model and tokenizer."""
    try:
        model_id = "google/flan-t5-base" # Using a smaller, efficient model
        st.sidebar.info(f"Loading model: {model_id}...")
        st.sidebar.warning("This may take a few minutes the first time as the model is downloaded.")

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_id)

        pipe = pipeline(
            "text2text-generation",
            model=model,
            tokenizer=tokenizer,
            max_length=512
        )
        local_llm = HuggingFacePipeline(pipeline=pipe)
        st.sidebar.success("LLM Loaded Successfully!")
        return local_llm
    except Exception as e:
        st.sidebar.error(f"Failed to load LLM: {e}")
        return None

# --- Main Application Logic ---
llm = load_llm() # Load the model when the script starts

# Process the context when the button is clicked
if submit_context and context_text:
    with st.spinner("Processing your text... This might take a moment."):
        try:
            with open("temp_context.txt", "w", encoding="utf-8") as f:
                f.write(context_text)

            loader = TextLoader("temp_context.txt", encoding="utf-8")
            documents = loader.load()

            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
            docs = text_splitter.split_documents(documents)

            embeddings = HuggingFaceEmbeddings(
                model_name="hkunlp/instructor-large",
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )

            vector_store = FAISS.from_documents(docs, embeddings)

            st.session_state.vector_store = vector_store
            st.success("Context processed and ready!")
            os.remove("temp_context.txt")
        except Exception as e:
            st.error(f"An error occurred during context processing: {e}")

# Handle Q&A interaction
st.header("🤔 Ask a Question")
question = st.text_input("Ask a question based on the context you provided:", key="question_input")
ask_button = st.button("Ask", use_container_width=True)

if ask_button and question:
    if 'vector_store' not in st.session_state:
        st.warning("Please process a context document first.")
    elif not llm:
         st.warning("LLM not available. Please check the loading status in the sidebar.")
    else:
        with st.spinner("Finding an answer..."):
            try:
                vector_store = st.session_state.vector_store
                retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 3})
                relevant_docs = retriever.get_relevant_documents(question)

                context_for_prompt = "\n".join([doc.page_content for doc in relevant_docs])

                template = """
                Use the following pieces of context to answer the question at the end.
                If you don't know the answer, just say that you don't know, don't try to make up an answer.

                Context: {context}

                Question: {question}

                Helpful Answer:
                """
                prompt = PromptTemplate(template=template, input_variables=["context", "question"])
                qa_chain = LLMChain(prompt=prompt, llm=llm)
                response = qa_chain.run(context=context_for_prompt, question=question)

                st.subheader("Answer:")
                st.write(response)

                with st.expander("Show Relevant Sources"):
                    for doc in relevant_docs:
                        st.info(doc.page_content)

            except Exception as e:
                st.error(f"An error occurred while getting the answer: {e}")