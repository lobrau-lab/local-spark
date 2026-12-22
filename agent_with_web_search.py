import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from web_search import WebSearchTool

class LocalSparkAgent:
    def __init__(self):
        self.tools = [
            WebSearchTool()
        ]
        
    def run(self, task: str) -> str:
        # For now, just return the search results
        # In a real implementation, this would use the tools to complete tasks
        search_tool = self.tools[0]
        return search_tool.run(task)
        
    def get_available_tools(self) -> list:
        return [tool.name for tool in self.tools]
        
    def execute_tool(self, tool_name: str, **kwargs) -> str:
        for tool in self.tools:
            if tool.name == tool_name:
                return tool.run(**kwargs)
        return "Tool not found"

# Example usage
if __name__ == "__main__":
    agent = LocalSparkAgent()
    print("Available tools:", agent.get_available_tools())
    
    # Example search
    result = agent.execute_tool("web_search", query="Python programming", num_results=3)
    print(result)