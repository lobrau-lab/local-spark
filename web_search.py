import json
from urllib.parse import urlencode
from urllib.request import urlopen

class WebSearchTool:
    def __init__(self):
        self.name = "web_search"
        self.description = "A tool to perform web searches and return relevant results"
        
    def search(self, query, num_results=5):
        """
        Perform a web search using DuckDuckGo API
        
        Args:
            query (str): The search query
            num_results (int): Number of results to return
            
        Returns:
            list: List of search results with title, url, and snippet
        """
        try:
            # Using DuckDuckGo's API for search
            url = "https://api.duckduckgo.com/"
            params = {
                'q': query,
                'format': 'json',
                'no_html': 1,
                'skip_disambig': 1
            }
            
            response_url = url + "?" + urlencode(params)
            with urlopen(response_url, timeout=10) as response:
                data = json.loads(response.read().decode("utf-8"))
            
            results = []
            if 'RelatedTopics' in data:
                for topic in data['RelatedTopics'][:num_results]:
                    if 'Text' in topic and 'FirstURL' in topic:
                        results.append({
                            'title': topic.get('Text', ''),
                            'url': topic.get('FirstURL', ''),
                            'snippet': topic.get('Text', '')
                        })
            
            return results
        except Exception as e:
            return ["Error performing search: " + str(e)]
            
    def run(self, query, num_results=5):
        """
        Run the web search tool
        
        Args:
            query (str): The search query
            num_results (int): Number of results to return
            
        Returns:
            str: Formatted search results
        """
        results = self.search(query, num_results)
        
        if not results:
            return "No results found for query: {}".format(query)
        
        formatted_results = "Web search results for \"{}\":\n\n".format(query)
        
        for i, result in enumerate(results, 1):
            formatted_results += "{}. {}\n   {}\n   {}\n\n".format(
                i,
                result.get('title', 'No title'),
                result.get('url', 'No URL'),
                result.get('snippet', 'No snippet')
            )
        
        return formatted_results
