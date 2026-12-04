#!/usr/bin/env python
# coding: utf-8

import os

import openai
import streamlit as st
from dotenv import load_dotenv, find_dotenv

_ = load_dotenv(find_dotenv())  # load .env file

openai.api_key = os.environ['OPENAI_API_KEY']


def generate_text(prompt):
    response = openai.completions.create(
        model="gpt-3.5-turbo-instruct",
        prompt=prompt,
        max_tokens=200,
        n=1,
        stop=None,
        temperature=0.7
    )
    return response.choices[0].text


def main():
    st.title("LLM Webapp using Streamlit")

    # Get user input
    user_input = st.text_area("Enter a prompt for LLM")

    # Button to trigger LLM
    if st.button("Generate LLM output"):
        # Call OpenAI's language model
        generated_text = generate_text(user_input)

        # Display generated output
        st.markdown("Generate Text: ")
        st.write(generated_text)


if __name__ == "__main__":
    main()
