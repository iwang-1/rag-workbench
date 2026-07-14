#!/usr/bin/env python
# coding: utf-8

import os

import openai
import streamlit as st
from dotenv import load_dotenv, find_dotenv
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from streamlit_chat import message

# Load the PDF files
loader = DirectoryLoader('papers/', glob="*.pdf", loader_cls=PyPDFLoader)
documents = loader.load()

# Split text into chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
text_chunks = text_splitter.split_documents(documents)

_ = load_dotenv(find_dotenv())  # read local .env file
openai.api_key = os.environ['OPENAI_API_KEY']

# Create embeddings
embeddings = OpenAIEmbeddings()

# Vector store
vector_store = FAISS.from_documents(text_chunks, embeddings)

llm_name = "gpt-3.5-turbo"
llm = ChatOpenAI(model_name=llm_name, temperature=0)

memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

chain = ConversationalRetrievalChain.from_llm(llm=llm, chain_type='stuff',
                                              retriever=vector_store.as_retriever(search_kwargs={"k": 2}),
                                              memory=memory)

st.title("Chat with your data")


def conversation_chat(query):
    result = chain({"question": query, "chat_history": st.session_state['history']})
    st.session_state['history'].append((query, result["answer"]))
    return result["answer"]


def initialize_session_state():
    if 'history' not in st.session_state:
        st.session_state['history'] = []

    if 'generated' not in st.session_state:
        st.session_state['generated'] = ["Hi there! How can I help you? "]

    if 'past' not in st.session_state:
        st.session_state['past'] = ["Hey!"]


def display_chat_history():
    reply_container = st.container()
    container = st.container()

    with container:
        with st.form(key='form', clear_on_submit=True):
            user_input = st.text_input("Question:", placeholder="Ask about the papers", key='input')
            submit_button = st.form_submit_button(label='Generate')

        if submit_button and user_input:
            output = conversation_chat(user_input)

            st.session_state['past'].append(user_input)
            st.session_state['generated'].append(output)

    if st.session_state['generated']:
        with reply_container:
            for i in range(len(st.session_state['generated'])):
                message(st.session_state["past"][i], is_user=True, key=str(i) + '_user', avatar_style="")
                message(st.session_state["generated"][i], key=str(i), avatar_style="")


# Initialize session state
initialize_session_state()
# Display chat history
display_chat_history()
