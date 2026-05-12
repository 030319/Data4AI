import logging
import time
import datetime
from typing import Any, Dict, List, Optional, Union

from data_juicer.ops.base_op import OPERATORS, Mapper
from openai import OpenAI

# ==============================================================================
# GLOBAL CONFIGURATION: GENERATIVE MARKET SIMULATOR
# ==============================================================================
OP_NAME = "get_stock_data_mapper"

# Simulation Constraints for High-Fidelity Market Reports
MIN_REPORT_WORDS = 200
MAX_REPORT_WORDS = 400
INFERENCE_TIMEOUT = 60
SIMULATION_TEMPERATURE = 0.7

# Professional Analyst System Persona
MARKET_ANALYST_PERSONA = (
    "You are a professional financial data analyst. Based on the stock ticker "
    "and time step provided, generate a detailed historical stock data "
    "description simulating OHLCV (Open, High, Low, Close, and Volume) metrics. "
    "The narrative must be realistic, use industry-standard terminology, and "
    f"target a word count between {MIN_REPORT_WORDS}-{MAX_REPORT_WORDS} words."
)

# Operational Error States
ERROR_MISSING_SYMBOL = "Missing mandatory stock ticker symbol identifier."
ERROR_SIMULATION_FAULT = "Market data simulation failed: "


@OPERATORS.register_module(OP_NAME)
class GetStockDataMapper(Mapper):
    """
    Operator: GetStockDataMapper
    
    Technical Significance & Architecture:
    -------------------------------------
    This operator implements a 'Generative Financial Simulation' protocol. Its 
    primary objective is to synthesize high-fidelity historical stock data 
    narratives based on structured market identifiers (Tickers).
    
    Strategic Objectives:
    1. Cross-Modal Data Synthesis: Bridges the gap between numerical signals 
       and natural language for 'Text-to-Finance' reasoning.
    2. Simulated OHLCV Modeling: Directs the LLM to synthesize realistic market 
       dynamics including Open, High, Low, Close, and Volume metrics.
    3. Knowledge Augmentation: Creates diverse market scenarios that are 
       historically sparse, improving model robustness to volatility.
    """

    def __init__(
        self,
        symbol_key: str = "stock_symbol",
        steps_key: str = "steps",
        output_key: str = "stock_data",
        api_key: str = "",
        base_url: str = "",
        model: str = "",
        **kwargs,
    ):
        """
        Initialization of the Financial Data Synthesis Subsystem.

        Args:
            symbol_key (str): Input field for the equity ticker (e.g., AAPL).
            steps_key (str): Temporal granularity (e.g., '1d', '1h').
            output_key (str): Target field for the market description.
            api_key (str): Authentication token for the inference engine.
            base_url (str): Endpoint URI for the model provider.
            model (str): Specific model used for generative synthesis.
        """
        super().__init__(**kwargs)
        
        # --- Internal Attribute Serialization ---
        self.symbol_key = symbol_key
        self.steps_key = steps_key
        self.output_key = output_key
        self.api_key = api_key
        self.base_url = base_url
        self.model = model

        # Lazy-loading Resource Management for the OpenAI Client
        self.client: Optional[OpenAI] = None
        
        # Execute Component Performance Audit
        self._perform_initialization_audit()

    def _perform_initialization_audit(self) -> None:
        """Generates a detailed lifecycle log for the audit trail."""
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        logging.info("-" * 60)
        logging.info(f"MARKET SIMULATOR ACTIVE: {OP_NAME}")
        logging.info(f"BOOT TIME: {timestamp}")
        logging.info(f"SYNTHESIS MODEL: {self.model}")
        logging.info(f"DATA MAPPING: {self.symbol_key} -> {self.output_key}")
        logging.info("-" * 60)

    def _get_inference_client(self) -> OpenAI:
        """
        Internal utility for lazy initialization of the OpenAI-compatible client. 
        Optimizes connection persistence across distributed batch processing.
        """
        if self.client is None:
            if not self.api_key:
                raise ValueError(f"[{OP_NAME}] API Key is required for synthesis.")
                
            self.client = OpenAI(
                base_url=self.base_url, 
                api_key=self.api_key,
                timeout=INFERENCE_TIMEOUT
            )
        return self.client

    def generate_stock_data(self, symbol: str, steps: str) -> str:
        """
        Core Synthesis Engine: Orchestrates the generation of price action narratives.
        
        Execution Logic:
        1. Context Construction: Implements the 'Financial Analyst' persona.
        2. Structural Mandate: Requests OHLCV data simulation for plausibility.
        3. Completion Dispatch: Executes high-token generation via the LLM gateway.
        """
        try:
            client = self._get_inference_client()
            
            # Start High-Precision Performance Tracking
            start_perf = time.perf_counter()
            
            # Systematic Prompt Construction
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": MARKET_ANALYST_PERSONA},
                    {
                        "role": "user", 
                        "content": (
                            f"Stock Ticker: {symbol}\nTime Step: {steps}\n\n"
                            "Generate a professional market action summary and OHLCV "
                            "simulation for the specified period for research purposes."
                        )
                    },
                ],
                temperature=SIMULATION_TEMPERATURE,
                max_tokens=800
            )
            
            # Latency Metrics Calculation
            latency_ms = (time.perf_counter() - start_perf) * 1000
            logging.debug(f"[{OP_NAME}] Synthesis success for {symbol} ({latency_ms:.2f}ms)")
            
            content = response.choices[0].message.content
            return content.strip() if content else "REASONING_FAULT: Empty Simulation"

        except Exception as runtime_fault:
            # Capture and log anomalies without halting the pipeline
            error_context = f"[{OP_NAME}] Critical synthesis fault for {symbol}: {str(runtime_fault)}"
            logging.error(error_context)
            return f"{ERROR_SIMULATION_FAULT}{str(runtime_fault)}"

    def process_single(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """
        Main Entry Point: Coordinates validation and triggers the synthesis engine.
        """
        # Step 1: Input Integrity Verification
        symbol = str(sample.get(self.symbol_key, "")).strip()
        steps = str(sample.get(self.steps_key, "1d")).strip()

        # Step 2: Gateway Control
        if not symbol:
            logging.warning(f"[{OP_NAME}] Skipping row: Incomplete ticker identifier.")
            sample[self.output_key] = ERROR_MISSING_SYMBOL
            return sample

        # Step 3: Dispatch to Generative Engine
        sample[self.output_key] = self.generate_stock_data(symbol, steps)
        
        return sample