"""
Simple Python HTTP Server for Codveda Dashboard
Serves CSV files and handles CORS for local development
"""

import http.server
import socketserver
import os
import json
from urllib.parse import parse_qs, urlparse

PORT = 8000

class CodvedaHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    """Custom HTTP request handler with CORS support"""
    
    def end_headers(self):
        """Add CORS headers to allow any origin"""
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        super().end_headers()
    
    def do_OPTIONS(self):
        """Handle preflight requests"""
        self.send_response(200)
        self.end_headers()
    
    def do_GET(self):
        """Handle GET requests"""
        parsed_path = urlparse(self.path)
        
        # Serve API endpoints
        if parsed_path.path == '/api/datasets':
            self.serve_datasets_list()
        elif parsed_path.path == '/api/data':
            self.serve_csv_data(parsed_path)
        else:
            # Serve static files
            super().do_GET()
    
    def serve_datasets_list(self):
        """Serve list of available datasets"""
        datasets = [
            {"name": "Iris Dataset", "path": "data/iris.csv", "rows": 150, "cols": 5, 
             "desc": "Flower measurements for 3 iris species", "target": "species"},
            {"name": "Stock Prices", "path": "data/Stock Prices Data Set.csv", "rows": 497472, "cols": 7,
             "desc": "Historical stock market data with 500K+ records", "target": "close"},
            {"name": "Social Media Sentiment", "path": "data/Sentiment dataset.csv", "rows": 732, "cols": 15,
             "desc": "Social media posts with sentiment labels", "target": "Sentiment"},
            {"name": "House Prices (Boston)", "path": "data/house_prediction_clean.csv", "rows": 452, "cols": 14,
             "desc": "Boston housing dataset for price prediction", "target": "MEDV"},
            {"name": "Customer Churn (80%)", "path": "data/churn-bigml-80.csv", "rows": 2666, "cols": 20,
             "desc": "80% of customer data for model training", "target": "Churn"},
            {"name": "Customer Churn (20%)", "path": "data/churn-bigml-20.csv", "rows": 667, "cols": 20,
             "desc": "20% of customer data for model testing", "target": "Churn"}
        ]
        
        self.send_response(200)
        self.send_header('Content-type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps(datasets).encode())
    
    def serve_csv_data(self, parsed_path):
        """Serve CSV data with limit parameter"""
        query = parse_qs(parsed_path.query)
        filepath = query.get('file', [''])[0]
        limit = int(query.get('limit', ['10'])[0])
        
        if not filepath or not os.path.exists(filepath):
            self.send_response(404)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({"error": f"File not found: {filepath}"}).encode())
            return
        
        try:
            import pandas as pd
            
            # Read CSV file
            df = pd.read_csv(filepath)
            
            # Get total rows
            total_rows = len(df)
            
            # Get first 'limit' rows
            sample = df.head(limit)
            
            # Convert to JSON
            data = {
                "total_rows": total_rows,
                "columns": df.columns.tolist(),
                "data": sample.to_dict('records')
            }
            
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())
            
        except Exception as e:
            self.send_response(500)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({"error": str(e)}).encode())

def main():
    """Start the server"""
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    with socketserver.TCPServer(("", PORT), CodvedaHTTPRequestHandler) as httpd:
        print("="*60)
        print("🚀 Codveda Data Analysis Dashboard Server")
        print("="*60)
        print(f"Server running at: http://localhost:{PORT}")
        print(f"Open dashboard: http://localhost:{PORT}/codveda_dashboard.html")
        print("\nPress Ctrl+C to stop the server")
        print("="*60)
        
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n\n👋 Server stopped. Goodbye!")

if __name__ == "__main__":
    main()