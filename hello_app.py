import streamlit as st
import hopsworks

st.set_page_config(page_title="Hello Hopsworks", page_icon="👋")

st.title("Hello, Hopsworks! 👋")

project = hopsworks.login()
st.success(f"Connected to project: **{project.name}**")

name = st.text_input("Your name", value="World")
st.write(f"Hello, {name}!")
