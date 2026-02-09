import streamlit as st
import validators
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
# from langchain_community.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import YoutubeLoader,UnstructuredURLLoader
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv
load_dotenv()



st.set_page_config(page_title="YouTube  or any website url summarizer",page_icon=":guardsman:" )
st.title("YouTube  or any website url summarizer")
st.subheader("Enter a YouTube video URL or any website URL to get a summary of its content.")





#get groq api key from environment variable
os.environ['GROQ_API_KEY_YT_SUMMARIZATION'] = os.getenv('GROQ_API_KEY_YT_SUMMARIZATION')




with st.sidebar:
    groq_api_key = st.text_input("Enter your Groq API Key",type="password")


generic_url = st.text_input("Enter a YouTube video URL or any website URL",label_visibility="collapsed")


llm = ChatGroq(model="qwen/qwen3-32b",groq_api_key=groq_api_key)

prompt_template = """
Provide a concise summary of the following content in 300 words.
Content:
{text}
"""

prompt = PromptTemplate(template=prompt_template, input_variables=["text"])


if st.button("Summarize the content from YT or URL"):
    #validate all the inputs
    if not groq_api_key.strip() and not generic_url.strip():
        st.error("Please enter both the Groq API Key and the URL.")
    elif not validators.url(generic_url):
        st.error("Please enter a valid URL.")
    else:
        try:
            with st.spinner("Summarizing the content..."):
                #loading website data
                if "youtube.com" in generic_url:
                    loader = YoutubeLoader.from_youtube_url(generic_url,add_video_info=False)
                else:
                    loader = UnstructuredURLLoader(urls=[generic_url],ssl_verify=False,headers={
                        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
                    })

                docs = loader.load()

                #chain for summarization(apply LCEL)
                output_parser = StrOutputParser()
                chain = prompt | llm | output_parser
                output_summary = chain.invoke(docs)

                st.success(output_summary)

        except Exception as e:
            st.error(f"An error occured: {str(e)}")        







