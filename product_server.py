from mcp.server.fastmcp import FastMCP

# MCP server for the product catalog (port 8002)
mcp = FastMCP("ProductServer", port=8002)

# Product data (fake). Numbers are plain numbers so the server can filter them.
PRODUCTS = [
    {"name": "NovaBook 14",     "price": 52000, "processor": "Intel Core i5 (13th Gen)", "brand": "Intel", "ram_gb": 16, "storage_gb": 512,  "gpu": "Integrated",   "weight_kg": 1.4},
    {"name": "ZenEdge 15",      "price": 58000, "processor": "AMD Ryzen 5 7535HS",       "brand": "AMD",   "ram_gb": 16, "storage_gb": 512,  "gpu": "Integrated",   "weight_kg": 1.7},
    {"name": "ByteMax G15",     "price": 64000, "processor": "Intel Core i5 (12th Gen)", "brand": "Intel", "ram_gb": 16, "storage_gb": 512,  "gpu": "RTX 3050 4GB", "weight_kg": 2.3},
    {"name": "AirLite 13",      "price": 45000, "processor": "Intel Core i3 (13th Gen)", "brand": "Intel", "ram_gb": 8,  "storage_gb": 256,  "gpu": "Integrated",   "weight_kg": 1.2},
    {"name": "CoreBook Pro 14", "price": 59500, "processor": "AMD Ryzen 7 7730U",        "brand": "AMD",   "ram_gb": 16, "storage_gb": 1024, "gpu": "Integrated",   "weight_kg": 1.4},
    {"name": "StudyMate 15",    "price": 38000, "processor": "AMD Ryzen 3 7320U",        "brand": "AMD",   "ram_gb": 8,  "storage_gb": 512,  "gpu": "Integrated",   "weight_kg": 1.6},
    {"name": "TitanForge 16",   "price": 89000, "processor": "Intel Core i7 (13th Gen)", "brand": "Intel", "ram_gb": 32, "storage_gb": 1024, "gpu": "RTX 4060 8GB", "weight_kg": 2.5},
]


# Tool 1: used by the web page to show the catalog
@mcp.tool()
def list_products() -> dict:
    """Return all laptops currently in stock."""
    return {"products": PRODUCTS}


# Tool 2: used by the AI agent to search with filters
@mcp.tool()
def search_products(
    max_price: int,
    min_ram_gb: int = 4,
    min_storage_gb: int = 128,
    processor_brand: str = "any",
    needs_dedicated_gpu: bool = False,
    max_weight_kg: float = 5.0,
) -> dict:
    """Search laptops in stock that match the customer's needs.

    max_price: highest price in rupees.
    min_ram_gb: minimum RAM in GB (for example 8 or 16).
    min_storage_gb: minimum storage in GB (for example 256, 512, 1024).
    processor_brand: "Intel", "AMD" or "any".
    needs_dedicated_gpu: True only for deep learning, gaming or video editing.
    max_weight_kg: highest weight in kg (use 1.6 if the customer wants a light laptop).
    """
    results = []
    for p in PRODUCTS:
        if p["price"] > max_price:
            continue
        if p["ram_gb"] < min_ram_gb:
            continue
        if p["storage_gb"] < min_storage_gb:
            continue
        if processor_brand.lower() != "any" and p["brand"].lower() != processor_brand.lower():
            continue
        if needs_dedicated_gpu and p["gpu"] == "Integrated":
            continue
        if p["weight_kg"] > max_weight_kg:
            continue
        results.append(p)

    return {"count": len(results), "products": results}


if __name__ == "__main__":
    mcp.run(transport="streamable-http")