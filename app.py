import streamlit as st
import pandas as pd
import plotly.express as px
from PIL import Image
import matplotlib.pyplot as plt
from vector import retriever
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

# Page configuration
st.set_page_config(
    page_title="Restaurant Review AI Assistant",
    page_icon="🍕",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #FF5733;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #900C3F;
        margin-bottom: 1rem;
    }
    .card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 3px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 20px;
    }
    .review-card {
        background-color: #fff8e1;
        border-left: 5px solid #ffc107;
        padding: 15px;
        margin-bottom: 10px;
        border-radius: 5px;
    }
    .rating-5 { border-left-color: #4CAF50; background-color: #E8F5E9; }
    .rating-4 { border-left-color: #8BC34A; background-color: #F1F8E9; }
    .rating-3 { border-left-color: #FFC107; background-color: #FFF8E1; }
    .rating-2 { border-left-color: #FF9800; background-color: #FFF3E0; }
    .rating-1 { border-left-color: #F44336; background-color: #FFEBEE; }
</style>
""", unsafe_allow_html=True)

# Load data
@st.cache_data
def load_data():
    return pd.read_csv("realistic_restaurant_reviews.csv")

df = load_data()

# Initialize LLM model
@st.cache_resource
def load_model():
    model = OllamaLLM(model="llama3.2")
    template = """
    You are an expert in answering questions about a pizza restaurant.
    
    Here are some relevant reviews: {reviews}
    
    Question: {question}
    
    Please provide a helpful, concise, and informative response based on the reviews.
    """
    prompt = ChatPromptTemplate.from_template(template)
    return prompt | model

chain = load_model()

# Sidebar
with st.sidebar:
    st.markdown('<div class="sub-header">About</div>', unsafe_allow_html=True)
    st.info(
        "This application uses AI to answer questions about restaurant reviews. "
        "It leverages RAG (Retrieval-Augmented Generation) to provide accurate and contextual responses."
    )
    
    st.markdown('<div class="sub-header">Rating Distribution</div>', unsafe_allow_html=True)
    fig = px.histogram(df, x="Rating", color="Rating", 
                     color_discrete_sequence=px.colors.sequential.Viridis,
                     title="Distribution of Ratings")
    fig.update_layout(bargap=0.2)
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown('<div class="sub-header">Sample Questions</div>', unsafe_allow_html=True)
    st.markdown("""
    - What do people like about the pizza crust?
    - Are there any complaints about the service?
    - What options are available for people with dietary restrictions?
    - What's the price range of pizzas?
    - Which pizzas are most recommended?
    """)

# Main content
st.markdown('<div class="main-header">🍕 Restaurant Review AI Assistant</div>', unsafe_allow_html=True)

st.markdown('<div class="card">', unsafe_allow_html=True)
question = st.text_input("Ask a question about the restaurant:", 
                        placeholder="e.g., What do customers say about the pizza crust?")

if question:
    with st.spinner("Searching for relevant reviews and generating response..."):
        # Get relevant reviews
        reviews = retriever.invoke(question)
        
        # Generate response
        result = chain.invoke({"reviews": reviews, "question": question})
        
        # Display response
        st.markdown("### AI Response")
        st.write(result)
        
        # Display relevant reviews
        st.markdown("### Relevant Reviews Used")
        
        # Extract review texts from the retriever results
        review_texts = [doc.page_content for doc in reviews]
        
        # Display each review with styling based on rating
        for i, review in enumerate(review_texts):
            # Extract title and review content
            parts = review.split(" ", 1)
            if len(parts) > 1:
                title, content = parts
            else:
                title, content = "Review", review
                
            # Try to find the rating from the original dataframe
            rating = None
            for _, row in df.iterrows():
                if row["Title"] in review and row["Review"] in review:
                    rating = row["Rating"]
                    break
            
            rating_class = f"rating-{rating}" if rating else ""
            
            st.markdown(f'<div class="review-card {rating_class}">', unsafe_allow_html=True)
            st.markdown(f"**{title}**")
            st.write(content)
            if rating:
                st.markdown(f"**Rating:** {'⭐' * int(rating)}")
            st.markdown('</div>', unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: gray;'>Developed with ❤️ using Streamlit and LangChain</p>", 
    unsafe_allow_html=True
)