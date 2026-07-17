Overview: This Python script is a terminal-based application that blends mathematical stock forecasting with an interactive AI chatbot.

Core Functions: 
Data Retrieval: Fetches historical and real-time market data using the yfinance library.
Quantitative Analysis: Calculates technical BUY/SELL/HOLD signals using moving averages and runs Monte Carlo simulations to project future asset prices.  
Visual Interface: Utilizes the rich library to render professional, stylized tables in the terminal and matplotlib to graph the historical and predicted price paths.
AI Integration: Initializes a live chatbot powered by the Google Gemini API (gemini-2.5-flash). The AI is fed the simulation results and can use a built-in tool to fetch real-time data on other stock tickers during the chat.


