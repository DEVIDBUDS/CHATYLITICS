import streamlit as st
import preprocessor
import helper
import matplotlib.pyplot as plt
import seaborn as sns
from openai import OpenAI
import os
from dotenv import load_dotenv
import pandas as pd

# ====== INITIAL SETUP ======
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    st.error("❌ API key not found. Please set it in your .env file as OPENAI_API_KEY.")
    st.stop()

client = OpenAI(api_key=api_key)

st.sidebar.title("Chatalytics_AI")
uploaded_file = st.sidebar.file_uploader("📂 Upload your WhatsApp chat (.txt or .csv)", type=["txt", "csv"])

# ====== WHATSAPP ANALYTICS ======
if uploaded_file is not None:
    file_name = uploaded_file.name.lower()

    # Handle .txt WhatsApp exports
    if file_name.endswith(".txt"):
        bytes_data = uploaded_file.getvalue()
        data = bytes_data.decode("utf-8")
        df = preprocessor.preprocess(data)

    # Handle your WhatsApp.csv file
    elif file_name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)

        required_cols = {"user", "message", "year", "month", "day", "hour", "minute"}
        if not required_cols.issubset(df.columns):
            st.error("❌ CSV must contain columns: 'user', 'message', 'year', 'month', 'day', 'hour', 'minute'.")
            st.stop()

        # Convert month names to numbers (if they are strings like "March")
        df["month"] = pd.to_datetime(df["month"], format="%B", errors="coerce").dt.month

        # Create a combined datetime column
        df["date"] = pd.to_datetime(
            dict(year=df["year"], month=df["month"], day=df["day"], hour=df["hour"], minute=df["minute"]),
            errors="coerce"
        )
        # Drop rows with invalid dates
        df = df.dropna(subset=["date"])

        # Clean message column: replace NaN with empty string and ensure all messages are strings
        df["message"] = df["message"].fillna("").astype(str)

        # Add helper columns
        df["only_date"] = df["date"].dt.date
        df["year"] = df["date"].dt.year
        df["month"] = df["date"].dt.month_name()
        df["day_name"] = df["date"].dt.day_name()
        df["hour"] = df["date"].dt.hour


    # ===== Preview Data =====
    st.subheader("Preview of Parsed Data")
    st.dataframe(df.head())

    # ===== Fetch unique users =====
    user_list = df['user'].unique().tolist()
    if 'group_notification' in user_list:
        user_list.remove('group_notification')
    user_list.sort()
    user_list.insert(0, "Overall")

    selected_user = st.sidebar.selectbox("Show analysis for", user_list)

    # Persist button click with session_state
    if st.sidebar.button("Show Analysis"):
        st.session_state.show_analysis = True

    if st.session_state.get("show_analysis", False):
        num_messages, words, num_media_messages, num_links = helper.fetch_stats(selected_user, df)

        # ===== Top Statistics =====
        st.title("📊 Top Statistics")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Messages", num_messages)
        with col2:
            st.metric("Total Words", words)
        with col3:
            st.metric("Media Shared", num_media_messages)
        with col4:
            st.metric("Links Shared", num_links)

        # ===== Monthly Timeline =====
        st.subheader("Monthly Timeline of Chats")
        timeline = helper.monthly_timeline(selected_user, df)
        if not timeline.empty:
            fig, ax = plt.subplots()
            ax.plot(timeline['time'], timeline['message'], color='green')
            ax.set_xlabel('Month')
            ax.set_ylabel('Messages')
            plt.xticks(rotation='vertical')
            st.pyplot(fig)
        else:
            st.warning("⚠️ Not enough data to show monthly timeline.")

        # ===== Daily Timeline =====
        st.subheader("Daily Timeline of Chats")
        daily_timeline = helper.daily_timeline(selected_user, df)
        if not daily_timeline.empty:
            fig, ax = plt.subplots()
            ax.plot(daily_timeline['only_date'], daily_timeline['message'], color='black')
            ax.set_xlabel('Date')
            ax.set_ylabel('Messages')
            plt.xticks(rotation='vertical')
            st.pyplot(fig)
        else:
            st.warning("⚠️ Not enough data to show daily timeline.")

        # ===== Activity Maps =====
        st.subheader("Activity Map")
        col1, col2 = st.columns(2)
        with col1:
            st.write("Most Busy Day")
            busy_day = helper.week_activity_map(selected_user, df)
            if not busy_day.empty:
                fig, ax = plt.subplots()
                ax.bar(busy_day.index, busy_day.values, color='purple')
                ax.set_xlabel('Day')
                ax.set_ylabel('Messages')
                plt.xticks(rotation='vertical')
                st.pyplot(fig)
            else:
                st.warning("⚠️ Not enough data to show busy day chart.")
        with col2:
            st.write("Most Busy Month")
            busy_month = helper.month_activity_map(selected_user, df)
            if not busy_month.empty:
                fig, ax = plt.subplots()
                ax.bar(busy_month.index, busy_month.values, color='orange')
                ax.set_xlabel('Month')
                ax.set_ylabel('Messages')
                plt.xticks(rotation='vertical')
                st.pyplot(fig)
            else:
                st.warning("⚠️ Not enough data to show busy month chart.")

        # ===== Weekly Heatmap =====
        st.subheader("Weekly Activity Heatmap")
        user_heatmap = helper.activity_heatmap(selected_user, df)
        if user_heatmap.empty:
            st.warning("⚠️ Not enough chat activity to generate a heatmap.")
        else:
            fig, ax = plt.subplots()
            sns.heatmap(user_heatmap, ax=ax)
            st.pyplot(fig)

        # ===== Busiest Users =====
        if selected_user == 'Overall':
            st.subheader("Most Active Users")
            x, new_df = helper.most_busy_users(df)
            if not x.empty:
                col1, col2 = st.columns(2)
                with col1:
                    fig, ax = plt.subplots()
                    ax.bar(x.index, x.values, color='red')
                    plt.xticks(rotation='vertical')
                    st.pyplot(fig)
                with col2:
                    st.dataframe(new_df)
            else:
                st.warning("⚠️ Not enough data to show active users.")

        # ===== WordCloud =====
        st.subheader("WordCloud")
        df_wc = helper.create_wordcloud(selected_user, df)
        if df_wc:
            fig, ax = plt.subplots()
            ax.imshow(df_wc)
            st.pyplot(fig)
        else:
            st.warning("⚠️ Not enough words to generate a WordCloud.")

        # ===== Most Common Words =====
        st.subheader("Most Common Words")
        most_common_df = helper.most_common_words(selected_user, df)
        if not most_common_df.empty:
            fig, ax = plt.subplots()
            ax.bar(most_common_df[0], most_common_df[1])
            plt.xticks(rotation='vertical')
            st.pyplot(fig)
        else:
            st.warning("⚠️ Not enough data for most common words.")

        # ===== Emoji Analysis =====
        st.subheader("Emoji Analysis")
        emoji_df = helper.emoji_helper(selected_user, df)
        if not emoji_df.empty:
            col1, col2 = st.columns(2)
            with col1:
                st.dataframe(emoji_df)
            with col2:
                fig, ax = plt.subplots()
                ax.pie(emoji_df['count'].head(), labels=emoji_df['emoji'].head(), autopct="%0.2f")
                st.pyplot(fig)
        else:
            st.warning("⚠️ No emojis found in this chat.")
else:
    st.info("⬅️ Please upload a WhatsApp chat file to begin analysis.")

# ====== AI CHATBOT ======
st.divider()
st.title("🧠 Chatalytics_AI Psychotherapist Chatbot")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

user_input = st.text_input("You:", "")

if user_input:
    st.session_state.chat_history.append({"role": "user", "content": user_input})

    ai_response = client.chat.completions.create(
        model="gpt-4o",  # Change to "gpt-5" when available
        messages=[
            {"role": "system", "content": "You are a kind, supportive, and empathetic psychotherapist chatbot."}
        ] + st.session_state.chat_history
    )

    bot_reply = ai_response.choices[0].message.content
    st.session_state.chat_history.append({"role": "assistant", "content": bot_reply})

# Display chat history
for msg in st.session_state.chat_history:
    if msg["role"] == "user":
        st.write(f"**You:** {msg['content']}")
    else:
        st.write(f"**Chatalytics_AI:** {msg['content']}")
