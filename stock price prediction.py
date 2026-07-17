import sys
import logging
from datetime import datetime, timedelta
from typing import Optional
import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import google.generativeai as genai

# Rich for professional CLI rendering
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt
from rich.markdown import Markdown

# ==============================================================================
# 🔑 PASTE YOUR GEMINI API KEY BELOW
# ==============================================================================
GEMINI_API_KEY = "your api key"
# ==============================================================================

# Configure logging
logging.basicConfig(level=logging.WARNING, format='%(levelname)s: %(message)s')

# ------------------------------------------------------------------------------
# 🛠️ AI TOOL: Real-Time Stock Fetcher
# This function is exposed to the AI so it can look up new stocks during the chat
# ------------------------------------------------------------------------------
def get_realtime_stock_info(ticker: str) -> dict:
    """
    Fetches real-time market data and company information for a given stock ticker.
    Call this function whenever the user asks about a new stock or wants suggestions.
    """
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        
        return {
            "ticker": ticker,
            "company_name": info.get("shortName", "Unknown"),
            "sector": info.get("sector", "Unknown"),
            "current_price": info.get("currentPrice", info.get("regularMarketPrice", "N/A")),
            "52_week_high": info.get("fiftyTwoWeekHigh", "N/A"),
            "52_week_low": info.get("fiftyTwoWeekLow", "N/A"),
            "market_cap": info.get("marketCap", "N/A"),
            "summary": info.get("longBusinessSummary", "No summary available.")[:500] + "..." 
        }
    except Exception as e:
        return {"error": f"Could not fetch data for {ticker}. It might be delisted or invalid."}

# ------------------------------------------------------------------------------
# APPLICATION CLASSES
# ------------------------------------------------------------------------------

class MarketDataFetcher:
    """Handles data retrieval from financial APIs using exact dates."""
    @staticmethod
    def fetch_historical_data(ticker: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> Optional[pd.Series]:
        try:
            kwargs = {}
            if start_date: kwargs['start'] = start_date
            if end_date: kwargs['end'] = end_date
            if not start_date and not end_date: kwargs['period'] = "1y"

            data = yf.download(ticker, progress=False, **kwargs)
            if data.empty: return None
            if isinstance(data['Close'], pd.DataFrame):
                return data['Close'][ticker].dropna()
            return data['Close'].dropna()
        except Exception as e:
            logging.error(f"Failed to fetch data for {ticker}: {e}")
            return None

class QuantitativeModel:
    """Handles mathematical models and technical indicators."""
    def __init__(self, historical_data: pd.Series, days_to_predict: int):
        self.data = historical_data
        self.current_price = float(self.data.iloc[-1])
        self.days_to_predict = max(1, days_to_predict)
        self.simulations = 1000

    def calculate_technical_signal(self) -> str:
        if len(self.data) < 50: return "HOLD (Insufficient Data)"
        sma20 = self.data.rolling(window=20).mean().iloc[-1]
        sma50 = self.data.rolling(window=50).mean().iloc[-1]
        
        if sma20 > sma50 * 1.02: return "BUY"
        elif sma20 < sma50 * 0.98: return "SELL"
        return "HOLD"

    def run_monte_carlo_simulation(self) -> dict:
        returns = self.data.pct_change().dropna()
        mu = returns.mean()
        sigma = returns.std()
        
        simulated_paths = np.zeros((self.days_to_predict, self.simulations))
        simulated_paths[0] = self.current_price
        
        for t in range(1, self.days_to_predict):
            random_shocks = np.random.normal(0, 1, self.simulations)
            simulated_paths[t] = simulated_paths[t-1] * np.exp((mu - 0.5 * sigma**2) + sigma * random_shocks)
            
        final_prices = simulated_paths[-1]
        median_target = np.median(final_prices)
        
        return {
            "paths": simulated_paths,
            "median_target": median_target,
            "expected_gain": ((median_target - self.current_price) / self.current_price) * 100,
            "win_probability": (np.sum(final_prices > self.current_price) / self.simulations) * 100,
            "volatility": sigma * np.sqrt(252) * 100
        }

class TerminalUI:
    """Manages the command line interface rendering."""
    def __init__(self):
        self.console = Console()

    def display_header(self):
        self.console.print(Panel("[bold cyan]Quantitative Analytics & LLM Engine[/bold cyan]\n[dim]Terminal Edition v5.1 - Live Stock Assistant Active[/dim]", expand=False, border_style="cyan"))

    def display_results_table(self, ticker: str, price: float, signal: str, target: float, gain: float, prob: float, target_date: str):
        table = Table(title=f"Analysis Results for {ticker} (Target: {target_date})", style="cyan")
        table.add_column("Metric", justify="right", style="cyan", no_wrap=True)
        table.add_column("Value", style="magenta")
        
        signal_color = "green" if "BUY" in signal else "red" if "SELL" in signal else "yellow"
        gain_color = "green" if gain > 0 else "red"
        
        table.add_row("Current/Last Price", f"${price:.2f}")
        table.add_row("Algorithmic Signal", f"[{signal_color}][bold]{signal}[/bold][/{signal_color}]")
        table.add_row("Median Target Price", f"${target:.2f}")
        table.add_row("Expected Net Gain", f"[{gain_color}]{gain:.2f}%[/{gain_color}]")
        table.add_row("Bullish Probability", f"{prob:.1f}%")
        
        self.console.print(table)

    def plot_data(self, ticker: str, historical: pd.Series, sim_paths: np.ndarray, target_date_str: str):
        self.console.print("[yellow]Generating visualization... Close the chart window to activate the Live AI Assistant.[/yellow]")
        plt.style.use('dark_background')
        plt.figure(figsize=(10, 6))
        
        hist_days = min(90, len(historical))
        plt.plot(range(-hist_days, 0), historical.iloc[-hist_days:], color='#00ffcc', label='Historical', linewidth=2)
        
        for i in range(50):
            plt.plot(range(0, len(sim_paths)), sim_paths[:, i], color='gray', alpha=0.1)
            
        median_path = np.median(sim_paths, axis=1)
        plt.plot(range(0, len(sim_paths)), median_path, color='#ff00ff', label='Projected Median', linestyle='--', linewidth=2)
        
        plt.title(f"{ticker} Forecast Horizon (Targeting {target_date_str})", fontsize=14, pad=15)
        plt.xlabel("Trading Days")
        plt.ylabel("Asset Price ($)")
        plt.legend()
        plt.grid(True, alpha=0.2)
        plt.tight_layout()
        plt.show()

class LiveAIAssistant:
    """Connects to Gemini API with Tools for real-time market search."""
    def __init__(self, console: Console, ticker: str, results: dict, current_price: float, signal: str, target_date: str):
        self.console = console
        self.ticker = ticker
        
        if GEMINI_API_KEY == "YOUR_API_KEY_HERE" or not GEMINI_API_KEY:
            self.console.print("\n[bold red]Setup Error: You forgot to paste your API key at the top of the script![/bold red]")
            self.api_active = False
            return
            
        try:
            genai.configure(api_key=GEMINI_API_KEY)
            
            model = genai.GenerativeModel(
                model_name='gemini-2.5-flash',
                tools=[get_realtime_stock_info] 
            )
            
            # FIXED: Added enable_automatic_function_calling=True
            self.chat_session = model.start_chat(
                history=[],
                enable_automatic_function_calling=True
            )
            
            system_prompt = f"""
            You are an elite quantitative trading assistant running in a terminal.
            The user has just run a Monte Carlo simulation on the stock: {ticker}.
            Here are the live results you must base your answers on:
            - Current Price: ${current_price:.2f}
            - Target Date: {target_date}
            - Median Predicted Target: ${results['median_target']:.2f}
            - Expected Gain: {results['expected_gain']:.2f}%
            - Bullish Probability: {results['win_probability']:.2f}%
            - Moving Average Signal: {signal}
            
            IMPORTANT RULES:
            1. Use Markdown styling for clear reading.
            2. If the user asks about OTHER stocks, asks for stock suggestions, or wants to check trending sectors, you MUST use the `get_realtime_stock_info` tool to fetch live data before answering. Try to use valid financial tickers (e.g., NVDA, MSFT, AMD, AMZN) to fetch updates.
            3. Do not offer explicit financial advice, but feel free to evaluate data trends, mathematical risk models, and general company fundamentals.
            """
            self.chat_session.send_message(system_prompt)
            self.api_active = True
            
        except Exception as e:
            self.console.print(f"[bold red]Failed to initialize AI:[/bold red] {e}")
            self.api_active = False

    def run_loop(self):
        if not self.api_active: return

        self.console.print(Panel(f"[bold green]Live AI Chatbot Fully Activated[/bold green]\nAsk about {self.ticker}, request general stock suggestions, or look up other tickers entirely. Type 'exit' to quit.", border_style="green", expand=False))
        
        while True:
            try:
                query = Prompt.ask("\n[bold blue]You[/bold blue]").strip()
                if query.lower() in ['exit', 'quit']:
                    self.console.print("[bold purple]AI:[/bold purple] Ending session. Happy trading!")
                    break
                if not query:
                    continue
                    
                with self.console.status("[purple]AI is processing data...[/purple]"):
                    response = self.chat_session.send_message(query)
                
                self.console.print("\n[bold purple]AI:[/bold purple]")
                self.console.print(Markdown(response.text))
                
            except Exception as e:
                self.console.print(f"[bold red]API Error:[/bold red] {e}")

def get_valid_date(prompt_text: str, default: str) -> str:
    while True:
        date_str = Prompt.ask(prompt_text, default=default).strip()
        if not date_str: return ""
        try:
            datetime.strptime(date_str, "%Y-%m-%d")
            return date_str
        except ValueError:
            print("[red]Invalid date format. Please use YYYY-MM-DD.[/red]")

def main():
    ui = TerminalUI()
    ui.display_header()
    
    ticker = Prompt.ask("\n[bold]Enter Initial Ticker Symbol[/bold] (e.g., AAPL)").upper()
    
    ui.console.print("\n[dim]Leave dates blank to use the default 1-year history and 30-day forecast.[/dim]")
    start_date = get_valid_date("[bold]History Start Date[/bold] (YYYY-MM-DD)", default="")
    end_date = get_valid_date("[bold]History End Date[/bold] (YYYY-MM-DD)", default="")
    
    default_target = (datetime.now() + timedelta(days=30)).strftime("%Y-%m-%d")
    target_date_str = get_valid_date("[bold]Future Target Date[/bold] (YYYY-MM-DD)", default=default_target)
    
    reference_date = datetime.strptime(end_date, "%Y-%m-%d") if end_date else datetime.now()
    target_date_obj = datetime.strptime(target_date_str, "%Y-%m-%d") if target_date_str else datetime.strptime(default_target, "%Y-%m-%d")
    
    days_to_predict = (target_date_obj - reference_date).days
    if days_to_predict <= 0:
        ui.console.print("[bold red]Error:[/bold red] Target date must be further in the future.")
        sys.exit(1)
    
    with ui.console.status(f"[cyan]Fetching initial market data for {ticker}..."):
        historical_data = MarketDataFetcher.fetch_historical_data(ticker, start_date, end_date)
        
    if historical_data is None or len(historical_data) < 2:
        ui.console.print("[bold red]Error:[/bold red] Unable to fetch data.")
        sys.exit(1)

    with ui.console.status("[magenta]Running quantitative models & simulations..."):
        model = QuantitativeModel(historical_data, days_to_predict)
        signal = model.calculate_technical_signal()
        sim_results = model.run_monte_carlo_simulation()

    ui.display_results_table(
        ticker, model.current_price, signal, 
        sim_results['median_target'], sim_results['expected_gain'], 
        sim_results['win_probability'], target_date_str or default_target
    )
    
    ui.plot_data(ticker, historical_data, sim_results['paths'], target_date_str or default_target)
    
    # Run the interactive assistant
    assistant = LiveAIAssistant(ui.console, ticker, sim_results, model.current_price, signal, target_date_str or default_target)
    assistant.run_loop()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nProcess terminated by user.")
        sys.exit(0)