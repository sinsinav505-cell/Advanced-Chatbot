import streamlit as st
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# -----------------------------
# Load your fine-tuned model
# -----------------------------
model_path = "chatbot_model"

@st.cache_resource
def load_chatbot():
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)
    chatbot = pipeline("text-generation", model=model, tokenizer=tokenizer)
    return tokenizer, chatbot

tokenizer, chatbot = load_chatbot()

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("💬 Chatbot (Fine-tuned DialoGPT)")
st.write("This chatbot is powered by your fine-tuned model!")

# Chat input and memory
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

user_input = st.text_input("You:", placeholder="Type your message here...")

if user_input:
    # Create prompt
    prompt = f"User: {user_input} Bot:"
    response = chatbot(prompt, max_length=120, pad_token_id=tokenizer.eos_token_id)
    bot_reply = response[0]['generated_text'].split("Bot:")[-1].strip()

    # Add to history
    st.session_state.chat_history.append(("You", user_input))
    st.session_state.chat_history.append(("Bot", bot_reply))

# Display chat
for sender, msg in st.session_state.chat_history:
    if sender == "You":
        st.markdown(f"**🧍‍♀️ You:** {msg}")
    else:
        st.markdown(f"**🤖 Bot:** {msg}")
