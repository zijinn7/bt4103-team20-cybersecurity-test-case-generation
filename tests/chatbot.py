import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import ast
import re

class DeveloperSalaryChatbot:
    def __init__(self, csv_file):
        """Initialize the chatbot with CSV data"""
        self.df = pd.read_csv(csv_file)
        self.setup_data()
        self.setup_vectorizer()
        
    def setup_data(self):
        """Process the CSV data for better querying"""
        # Parse the language lists from strings
        self.df['Languages'] = self.df['Top3Languages'].apply(self.parse_languages)
        
        # Create searchable text for each row
        self.df['SearchText'] = self.df.apply(self.create_search_text, axis=1)
        
        # Store all unique languages for reference
        all_languages = []
        for lang_list in self.df['Languages']:
            all_languages.extend(lang_list)
        self.unique_languages = list(set(all_languages))
        
    def parse_languages(self, lang_string):
        """Parse the language string into a list"""
        try:
            return ast.literal_eval(lang_string)
        except:
            return []
    
    def create_search_text(self, row):
        """Create searchable text combining all relevant information"""
        dev_type = row['DevType'].lower()
        languages = ' '.join(row['Languages']).lower()
        salary = str(row['MedianYearlySalary'])
        
        return f"{dev_type} {languages} salary {salary}"
    
    def setup_vectorizer(self):
        """Setup TF-IDF vectorizer for similarity matching"""
        self.vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df['SearchText'])
    
    def get_response(self, user_query):
        """Generate response based on user query"""
        query_lower = user_query.lower()
        
        # Check for specific question patterns
        if any(word in query_lower for word in ['salary', 'pay', 'earn', 'make', 'income']):
            return self.handle_salary_query(user_query)
        elif any(word in query_lower for word in ['language', 'tech', 'skill', 'programming']):
            return self.handle_language_query(user_query)
        elif any(word in query_lower for word in ['job', 'role', 'position', 'developer', 'engineer']):
            return self.handle_job_query(user_query)
        elif any(word in query_lower for word in ['highest', 'best', 'top', 'maximum']):
            return self.handle_comparison_query(user_query, ascending=False)
        elif any(word in query_lower for word in ['lowest', 'minimum', 'cheapest']):
            return self.handle_comparison_query(user_query, ascending=True)
        else:
            return self.handle_general_query(user_query)
    
    def handle_salary_query(self, query):
        """Handle salary-related questions"""
        # Find most relevant job type
        job_match = self.find_best_match(query)
        
        if job_match is not None:
            row = self.df.iloc[job_match]
            return f"The median yearly salary for {row['DevType']} is ${row['MedianYearlySalary']:,.0f}. Their top 3 languages are: {', '.join(row['Languages'])}."
        
        # If no specific match, provide general salary info
        avg_salary = self.df['MedianYearlySalary'].mean()
        max_salary = self.df['MedianYearlySalary'].max()
        min_salary = self.df['MedianYearlySalary'].min()
        
        return f"Here's salary info from the dataset:\n" \
               f"• Average salary: ${avg_salary:,.0f}\n" \
               f"• Highest: ${max_salary:,.0f}\n" \
               f"• Lowest: ${min_salary:,.0f}"
    
    def handle_language_query(self, query):
        """Handle programming language questions"""
        # Count language frequency
        lang_count = {}
        for lang_list in self.df['Languages']:
            for lang in lang_list:
                lang_count[lang] = lang_count.get(lang, 0) + 1
        
        # Sort by frequency
        sorted_langs = sorted(lang_count.items(), key=lambda x: x[1], reverse=True)
        
        return f"Most popular languages in the dataset:\n" + \
               "\n".join([f"• {lang}: appears in {count} job types" for lang, count in sorted_langs[:5]])
    
    def handle_job_query(self, query):
        """Handle job type questions"""
        job_match = self.find_best_match(query)
        
        if job_match is not None:
            row = self.df.iloc[job_match]
            return f"{row['DevType']}:\n" \
                   f"• Median salary: ${row['MedianYearlySalary']:,.0f}\n" \
                   f"• Top languages: {', '.join(row['Languages'])}"
        
        return "Available job types:\n" + \
               "\n".join([f"• {job}" for job in self.df['DevType'].tolist()])
    
    def handle_comparison_query(self, query, ascending=False):
        """Handle highest/lowest comparison queries"""
        if 'salary' in query.lower():
            sorted_df = self.df.sort_values('MedianYearlySalary', ascending=ascending)
            top_3 = sorted_df.head(3)
            
            direction = "lowest" if ascending else "highest"
            result = f"Top 3 {direction} paying jobs:\n"
            
            for _, row in top_3.iterrows():
                result += f"• {row['DevType']}: ${row['MedianYearlySalary']:,.0f}\n"
            
            return result
        else:
            return self.handle_general_query(query)
    
    def handle_general_query(self, query):
        """Handle general queries using similarity matching"""
        job_match = self.find_best_match(query)
        
        if job_match is not None:
            row = self.df.iloc[job_match]
            return f"Most relevant result for '{query}':\n" \
                   f"{row['DevType']}\n" \
                   f"• Salary: ${row['MedianYearlySalary']:,.0f}\n" \
                   f"• Languages: {', '.join(row['Languages'])}"
        
        return "I couldn't find specific information about that. Try asking about:\n" \
               "• Salaries for specific job types\n" \
               "• Programming languages\n" \
               "• Job comparisons (highest/lowest paying)\n" \
               "• Specific developer roles"
    
    def find_best_match(self, query):
        """Find the best matching row using TF-IDF similarity"""
        query_tfidf = self.vectorizer.transform([query.lower()])
        similarities = cosine_similarity(query_tfidf, self.tfidf_matrix).flatten()
        
        # Return index of best match if similarity is above threshold
        best_match_idx = similarities.argmax()
        if similarities[best_match_idx] > 0.1:  # Minimum similarity threshold
            return best_match_idx
        return None
    
    def chat(self):
        """Interactive chat interface"""
        print("👨‍💻 Developer Salary Chatbot")
        print("Ask me about developer salaries, programming languages, or job types!")
        print("Type 'quit' to exit.\n")
        
        while True:
            user_input = input("You: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'bye']:
                print("Chatbot: Goodbye! 👋")
                break
            
            if not user_input:
                continue
                
            response = self.get_response(user_input)
            print(f"Chatbot: {response}\n")

# Example usage
if __name__ == "__main__":
    # Initialize chatbot
    chatbot = DeveloperSalaryChatbot("tests/2025_survey_processed.csv")
    
    # Test some queries
    test_queries = [
        "What's the salary for a backend developer?",
        "Which programming languages are most popular?",
        "What's the highest paying job?",
        "Tell me about mobile developers",
        "What languages do data engineers use?"
    ]
    
    print("🧪 Testing chatbot responses:\n")
    for query in test_queries:
        print(f"Q: {query}")
        print(f"A: {chatbot.get_response(query)}\n")
    
    # Uncomment the line below to start interactive chat
    chatbot.chat()