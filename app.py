import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
from sentence_transformers import SentenceTransformer
import json
import time
from typing import List, Dict, Tuple
import re
from urllib.parse import urlparse
import io
from sklearn.decomposition import PCA

# Configure Streamlit page
st.set_page_config(
    page_title="SEO Content Embedding Analyzer", 
    page_icon="🔍", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    .similarity-high { color: #28a745; font-weight: bold; }
    .similarity-medium { color: #ffc107; font-weight: bold; }
    .similarity-low { color: #dc3545; font-weight: bold; }
    .section-analysis {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #007bff;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

class SEOEmbeddingAnalyzer:
    """SEO Content Analyzer using real embeddings and semantic similarity"""
    
    def __init__(self, model):
        self.model = model
        self.embedding_cache = {}
        
    def get_embedding(self, text: str) -> List[float]:
        """Generate embedding for a given text using a sentence-transformer model."""
        if text in self.embedding_cache:
            return self.embedding_cache[text]

        # The model.encode function returns a numpy array.
        # The model 'all-MiniLM-L6-v2' produces 384-dimensional vectors.
        embedding = self.model.encode(text, convert_to_numpy=True)
        
        self.embedding_cache[text] = embedding.tolist()
        return self.embedding_cache[text]
    
    def cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors"""
        # Convert to numpy arrays for calculation
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)
        
        dot_product = np.dot(vec1, vec2)
        norm_a = np.linalg.norm(vec1)
        norm_b = np.linalg.norm(vec2)
        return dot_product / (norm_a * norm_b) if norm_a > 0 and norm_b > 0 else 0.0
    
    def extract_sections(self, content: str) -> Dict[str, str]:
        """Extract sections based on headings"""
        sections = {}
        lines = content.split('\n')
        current_section = "Introduction"
        current_content = []
        
        for line in lines:
            line = line.strip()
            # Check for heading patterns (H1-H6, markdown style, or simple caps)
            if (line.startswith('#') or 
                (len(line) > 0 and len(line) < 100 and 
                 (line.isupper() or line.title() == line) and 
                 not line.endswith('.') and not line.endswith(','))):
                
                # Save previous section
                if current_content:
                    sections[current_section] = '\n'.join(current_content).strip()
                
                # Start new section
                current_section = line.replace('#', '').strip()
                current_content = []
            else:
                if line:  # Skip empty lines
                    current_content.append(line)
        
        # Save the last section
        if current_content:
            sections[current_section] = '\n'.join(current_content).strip()
        
        return sections
    
    def analyze_content_vs_queries(self, content: str, queries: List[str]) -> Dict:
        """Analyze content sections against queries"""
        sections = self.extract_sections(content)
        
        # Get whole article embedding
        whole_article_embedding = self.get_embedding(content)
        
        results = {
            'whole_article': {},
            'sections': {},
            'whole_article_embedding': whole_article_embedding,
            'section_embeddings': {},
            'query_embeddings': {},
            'section_names': list(sections.keys()),
            'queries': queries
        }
        
        # Analyze whole article vs queries
        for query in queries:
            query_embedding = self.get_embedding(query)
            similarity = self.cosine_similarity(whole_article_embedding, query_embedding)
            results['whole_article'][query] = similarity
            results['query_embeddings'][query] = query_embedding
        
        # Analyze each section vs queries
        for section_name, section_content in sections.items():
            if len(section_content.strip()) < 10:  # Skip very short sections
                continue
                
            section_embedding = self.get_embedding(section_content)
            results['sections'][section_name] = {}
            results['section_embeddings'][section_name] = section_embedding
            
            for query in queries:
                query_embedding = self.get_embedding(query)
                similarity = self.cosine_similarity(section_embedding, query_embedding)
                results['sections'][section_name][query] = similarity
        
        return results
    
    def get_similarity_category(self, score: float) -> str:
        """Categorize similarity scores with more realistic thresholds"""
        if score >= 0.6:
            return "Strong Match"
        elif score >= 0.4:
            return "Good Match"
        elif score >= 0.2:
            return "Moderate Match"
        else:
            return "Weak Match"
    
    def get_similarity_color(self, score: float) -> str:
        """Get color based on similarity score with adjusted thresholds"""
        if score >= 0.6:
            return "#28a745"  # Green
        elif score >= 0.4:
            return "#17a2b8"  # Blue
        elif score >= 0.2:
            return "#ffc107"  # Yellow
        else:
            return "#dc3545"  # Red

@st.cache_resource
def load_model():
    """Load the sentence-transformer model and cache it."""
    with st.spinner("Loading embedding model... This may take a moment on first run."):
        model = SentenceTransformer('all-MiniLM-L6-v2')
    return model

def main():
    st.markdown('<div class="main-header">🔍 SEO Content Embedding Analyzer</div>', unsafe_allow_html=True)
    
    st.markdown("""
    ### Analyze Your Content with Semantic Similarity
    This tool uses embedding vectors and cosine similarity to understand how well your content matches search queries - 
    going beyond simple keyword matching to understand **meaning and context**.
    
    **Key Features:**
    - 🎯 **Whole Article Analysis**: Get overall content-query relevance
    - 📑 **Section-by-Section Breakdown**: Identify which parts of your content work best
    - 📊 **Visual Similarity Scoring**: Easy-to-read heatmaps and charts
    - 💡 **SEO Recommendations**: Actionable insights for content optimization
    """)
    
    model = load_model()
    analyzer = SEOEmbeddingAnalyzer(model)

    # Initialize session state for demo content if it doesn't exist
    if 'demo_content' not in st.session_state:
        st.session_state.demo_content = ""
        st.session_state.demo_queries = ""
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        st.subheader("Analysis Type")
        analysis_mode = st.radio(
            "Choose analysis mode:",
            ["Quick Analysis", "Comprehensive Analysis", "Competitor Comparison"]
        )
        
        st.subheader("Similarity Thresholds")
        strong_threshold = st.slider("Strong Match Threshold", 0.0, 1.0, 0.6, 0.05)
        moderate_threshold = st.slider("Moderate Match Threshold", 0.0, 1.0, 0.4, 0.05)
        off_topic_threshold = st.slider("Off-Topic Threshold", 0.0, 1.0, 0.2, 0.05)
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📝 Content Input")
        content_input_method = st.radio("Content Input Method:", ["Paste Text", "Upload File", "URL (Demo)"])
        
        content = ""
        if content_input_method == "Paste Text":
            content = st.text_area("Paste your article content:", height=300, 
                                 placeholder="Paste your full article content here...", value=st.session_state.demo_content)
        
        elif content_input_method == "Upload File":
            uploaded_file = st.file_uploader("Upload a text file:", type=['txt', 'md'])
            if uploaded_file:
                content = str(uploaded_file.read(), "utf-8")
                st.success(f"✅ File uploaded successfully! ({len(content)} characters)")
        
        elif content_input_method == "URL (Demo)":
            url = st.text_input("Enter URL:", placeholder="https://example.com/article")
            if url:
                st.warning("🔧 URL fetching is demo mode - paste content directly for best results")
                # In real implementation, you'd fetch and parse the URL content
                content = "Demo content would be fetched from URL..."
    
    with col2:
        st.subheader("🎯 Target Queries")
        
        query_input_method = st.radio("Query Input Method:", ["Manual Entry", "Upload CSV", "Generate Suggestions"])
        
        queries = []
        if query_input_method == "Manual Entry":
            query_text = st.text_area("Enter your target queries (one per line):", 
                                    height=200,
                                    placeholder="why ai makes things up\nai hallucination causes\nmachine learning errors", value=st.session_state.demo_queries)
            if query_text.strip():
                queries = [q.strip() for q in query_text.split('\n') if q.strip()]
        
        elif query_input_method == "Upload CSV":
            query_file = st.file_uploader("Upload CSV with queries:", type=['csv'])
            if query_file:
                df = pd.read_csv(query_file)
                if 'query' in df.columns:
                    queries = df['query'].tolist()
                    st.success(f"✅ Loaded {len(queries)} queries from CSV")
                else:
                    st.error("CSV must have a 'query' column")
        
        elif query_input_method == "Generate Suggestions":
            seed_query = st.text_input("Enter a seed query:", placeholder="AI hallucination")
            if st.button("🚀 Generate Query Variations"):
                if seed_query:
                    # Mock query generation - in real implementation, use LLM or keyword tools
                    base_variations = [
                        seed_query,
                        f"why {seed_query}",
                        f"how to fix {seed_query}",
                        f"{seed_query} causes",
                        f"{seed_query} solutions",
                        f"understanding {seed_query}"
                    ]
                    queries = base_variations[:6]
                    st.success(f"Generated {len(queries)} query variations!")
    
    # Analysis section
    if content and queries:
        st.markdown("---")
        st.header("📊 Analysis Results")
        
        with st.spinner("🔄 Analyzing content with embedding vectors..."):
            # Simulate processing time for realism
            time.sleep(1)
            results = analyzer.analyze_content_vs_queries(content, queries)
        
        # Results tabs
        tab1, tab2, tab3, tab4 = st.tabs(["🎯 Overview", "📑 Section Analysis", "📈 Visualizations", "💡 Recommendations"])
        
        with tab1:
            st.subheader("Whole Article Performance")
            
            # Create metrics for whole article
            cols = st.columns(len(queries))
            for i, query in enumerate(queries):
                score = results['whole_article'][query]
                category = analyzer.get_similarity_category(score)
                with cols[i]:
                    st.metric(
                        label=f"📝 {query[:30]}...",
                        value=f"{score:.3f}",
                        delta=category
                    )
            
            # Create summary table
            summary_data = []
            for query in queries:
                score = results['whole_article'][query]
                summary_data.append({
                    'Query': query,
                    'Similarity Score': f"{score:.3f}",
                    'Category': analyzer.get_similarity_category(score),
                    'Status': '✅ Strong' if score >= strong_threshold else '⚠️ Moderate' if score >= moderate_threshold else '❌ Weak'
                })
            
            st.dataframe(pd.DataFrame(summary_data), use_container_width=True)
        
        with tab2:
            st.subheader("Section-by-Section Analysis")
            
            if results['sections']:
                for section_name in results['sections'].keys():
                    with st.expander(f"📑 {section_name}", expanded=False):
                        section_scores = results['sections'][section_name]
                        
                        # Create columns for each query score
                        score_cols = st.columns(len(queries))
                        for i, query in enumerate(queries):
                            score = section_scores[query]
                            color = analyzer.get_similarity_color(score)
                            with score_cols[i]:
                                st.markdown(f"""
                                <div style="text-align: center; padding: 0.5rem; border-radius: 5px; background-color: {color}20; border: 1px solid {color};">
                                    <strong>{query}</strong><br>
                                    <span style="color: {color}; font-size: 1.2em; font-weight: bold;">{score:.3f}</span>
                                </div>
                                """, unsafe_allow_html=True)
                        
                        # Best and worst performing queries for this section
                        best_query = max(section_scores.items(), key=lambda x: x[1])
                        worst_query = min(section_scores.items(), key=lambda x: x[1])
                        
                        st.markdown(f"""
                        **🎯 Best Match:** {best_query[0]} ({best_query[1]:.3f})  
                        **⚠️ Weakest Match:** {worst_query[0]} ({worst_query[1]:.3f})
                        """)
            else:
                st.warning("No sections detected. Try adding headings to your content.")
        
        with tab3:
            st.subheader("Visual Analysis")
            
            # Create heatmap data
            if results['sections']:
                heatmap_data = []
                for section in results['sections'].keys():
                    for query in queries:
                        heatmap_data.append({
                            'Section': section,
                            'Query': query,
                            'Similarity': results['sections'][section][query]
                        })
                
                heatmap_df = pd.DataFrame(heatmap_data)
                pivot_df = heatmap_df.pivot(index='Section', columns='Query', values='Similarity')
                
                # Create heatmap
                fig = px.imshow(
                    pivot_df.values,
                    x=pivot_df.columns,
                    y=pivot_df.index,
                    color_continuous_scale='RdYlGn',
                    title="Content Section vs Query Similarity Heatmap"
                )
                fig.update_layout(height=max(400, len(pivot_df.index) * 40))
                st.plotly_chart(fig, use_container_width=True)
                
                # Performance comparison chart
                st.subheader("Query Performance Comparison")
                
                # Calculate average scores per query across all sections
                query_avg_scores = []
                for query in queries:
                    scores = [results['sections'][section][query] for section in results['sections'].keys()]
                    avg_score = np.mean(scores)
                    query_avg_scores.append({'Query': query, 'Average Score': avg_score})
                
                avg_df = pd.DataFrame(query_avg_scores)
                fig_bar = px.bar(
                    avg_df, 
                    x='Query', 
                    y='Average Score',
                    title="Average Similarity Score by Query",
                    color='Average Score',
                    color_continuous_scale='RdYlGn'
                )
                st.plotly_chart(fig_bar, use_container_width=True)
        
                # --- NEW FEATURE: 2D Embedding Visualization ---
                st.subheader("Semantic Space Visualization (PCA)")
                
                # Collect all embeddings and labels
                all_embeddings = []
                labels = []
                types = []

                # Add whole article
                all_embeddings.append(results['whole_article_embedding'])
                labels.append('Whole Article')
                types.append('Content')

                # Add sections
                for section_name, section_embedding in results['section_embeddings'].items():
                    all_embeddings.append(section_embedding)
                    labels.append(section_name)
                    types.append('Section')

                # Add queries
                for query, query_embedding in results['query_embeddings'].items():
                    all_embeddings.append(query_embedding)
                    labels.append(query)
                    types.append('Query')

                # Perform PCA
                if len(all_embeddings) > 2:
                    pca = PCA(n_components=2)
                    projected_embeddings = pca.fit_transform(np.array(all_embeddings))
                    
                    vis_df = pd.DataFrame(projected_embeddings, columns=['x', 'y'])
                    vis_df['label'] = labels
                    vis_df['type'] = types
                    
                    fig_pca = px.scatter(vis_df, x='x', y='y', text='label', color='type',
                                         title="2D Projection of Semantic Space",
                                         labels={'x': 'Principal Component 1', 'y': 'Principal Component 2'},
                                         hover_data={'label': True, 'type': True, 'x': False, 'y': False})
                    fig_pca.update_traces(textposition='top center')
                    fig_pca.update_layout(height=600)
                    st.plotly_chart(fig_pca, use_container_width=True)
                    st.info("This chart visualizes the semantic relationships between your content and queries. Items that are closer together are more similar in meaning.")

        with tab4:
            st.subheader("SEO Recommendations")
            
            recommendations = [] # Using a list to maintain order
            rec_set = set() # Using a set to avoid duplicate recommendations

            def add_recommendation(priority, issue, recommendation, action):
                # Create a unique key for the recommendation to avoid duplicates
                rec_key = (priority, issue, action)
                if rec_key not in rec_set:
                    recommendations.append({
                        'Priority': priority,
                        'Issue': issue,
                        'Recommendation': recommendation,
                        'Action': action
                    })
                    rec_set.add(rec_key)
            
            # Analyze whole article performance
            avg_whole_score = np.mean(list(results['whole_article'].values()))
            if avg_whole_score < moderate_threshold:
                # Filter out off-topic queries from the "worst queries" list to give better advice
                relevant_worst_queries = sorted(
                    [q for q in results['whole_article'].items() if q[1] >= off_topic_threshold], 
                    key=lambda x: x[1]
                )[:2]
                
                if relevant_worst_queries:
                    worst_query_names = [f"'{q[0]}'" for q in relevant_worst_queries]
                    add_recommendation(
                        'High', 'Low Overall Relevance',
                        f"The content's average score is low ({avg_whole_score:.2f}). It struggles most with relevant queries like {', '.join(worst_query_names)}. Broadly revise the content to better align with these topics.",
                        'Content Strategy Revision'
                    )
            
            # Analyze section performance
            if results['sections']:
                # Find queries that are poorly covered by any section
                for query in queries:
                    section_scores = {sec: results['sections'][sec][query] for sec in results['sections']}
                    best_section_for_query, max_score = max(section_scores.items(), key=lambda item: item[1])

                    # Recommendation for well-performing queries/sections
                    if max_score >= strong_threshold:
                        add_recommendation(
                            'Low', 'High-Performing Topic',
                            f'The query "{query}" is strongly covered in section "{best_section_for_query}" (score: {max_score:.2f}). Consider expanding this section or using it as a model for others.',
                            'Content Expansion'
                        )
                    
                    # Recommendation for poorly covered queries
                    elif max_score < moderate_threshold: # This query is not well covered in any section
                        # NEW INSIGHT LAYER: Check if the query is even relevant to the whole article
                        whole_article_score_for_query = results['whole_article'][query]

                        if whole_article_score_for_query < off_topic_threshold:
                            # The query is likely off-topic for the entire article
                            add_recommendation(
                                'Medium', 'Query-Content Mismatch',
                                f'The query "{query}" seems thematically unrelated to your content (overall score: {whole_article_score_for_query:.2f}). Forcing this topic may dilute your article\'s focus. Consider creating a separate article for this query.',
                                'Strategic Review'
                            )
                        else:
                            # The query is relevant overall, but no specific section covers it well. This is a true content gap.
                            most_relevant_section, _ = max(section_scores.items(), key=lambda item: item[1])
                            add_recommendation(
                            'High', 'Content Gap',
                                f'The query "{query}" is not well-covered in any specific section (top score is only {max_score:.2f}). Consider adding content about this topic to the most related section: "{most_relevant_section}".',
                                'Content Gap Filling'
                            )

                # Find sections that are generally weak across all queries
                for section, scores in results['sections'].items():
                    avg_score = np.mean(list(scores.values()))
                    if avg_score < 0.25: # A threshold for a generally weak section
                        worst_query_for_section, _ = min(scores.items(), key=lambda item: item[1])
                        add_recommendation(
                            'Medium', 'Underperforming Section',
                            f'The section "{section}" has low relevance across all queries (avg score: {avg_score:.2f}). It is particularly weak for "{worst_query_for_section}". Review or rewrite this section to improve its focus.',
                            'Content Optimization'
                        )
            
            # Display recommendations
            if recommendations:
                # Sort recommendations by priority
                priority_map = {'High': 0, 'Medium': 1, 'Low': 2}
                recommendations.sort(key=lambda x: priority_map[x['Priority']])
                for i, rec in enumerate(recommendations):
                    priority_color = {'High': '#dc3545', 'Medium': '#ffc107', 'Low': '#28a745'}
                    st.markdown(f"""
                    <div class="section-analysis" style="border-left-color: {priority_color[rec['Priority']]};">
                        <strong>🚨 {rec['Priority']} Priority: {rec['Issue']}</strong><br>
                        📋 {rec['Recommendation']}<br>
                        <em>Action Required: {rec['Action']}</em>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.success("🎉 Great job! Your content shows good semantic alignment with your target queries.")
            
            # Export functionality
            st.subheader("📁 Export Results")
            
            if st.button("📊 Generate CSV Report"):
                # Create comprehensive CSV data
                csv_data = []
                
                # Add whole article data
                for query in queries:
                    csv_data.append({
                        'Content Type': 'Whole Article',
                        'Section': 'Full Content',
                        'Query': query,
                        'Similarity Score': results['whole_article'][query],
                        'Category': analyzer.get_similarity_category(results['whole_article'][query]),
                        'Recommendation': 'Review overall content strategy' if results['whole_article'][query] < moderate_threshold else 'Good overall alignment'
                    })
                
                # Add section data
                for section_name in results['sections'].keys():
                    for query in queries:
                        score = results['sections'][section_name][query]
                        csv_data.append({
                            'Content Type': 'Section',
                            'Section': section_name,
                            'Query': query,
                            'Similarity Score': score,
                            'Category': analyzer.get_similarity_category(score),
                            'Recommendation': 'Expand this section' if score > strong_threshold else 'Consider optimization' if score > moderate_threshold else 'Low relevance - review or remove'
                        })
                
                csv_df = pd.DataFrame(csv_data)
                csv_string = csv_df.to_csv(index=False)
                
                st.download_button(
                    label="⬇️ Download Full Analysis Report (CSV)",
                    data=csv_string,
                    file_name=f"seo_embedding_analysis_{int(time.time())}.csv",
                    mime="text/csv"
                )
    
    else:
        # Show example/demo section
        st.markdown("---")
        st.header("🚀 Try the Demo")
        
        if st.button("Load Demo Content & Queries"):
            # Set demo content in session state to populate fields
            demo_content = """# Why AI Makes Things Up: Understanding Hallucinations

## Introduction
Artificial Intelligence systems, particularly large language models, sometimes generate information that sounds plausible but is factually incorrect. This phenomenon is called "hallucination."

## What Are AI Hallucinations?
AI hallucinations occur when models generate confident-sounding responses that contain false information. Unlike human hallucinations, AI hallucinations aren't based on sensory experiences but on pattern matching gone wrong.

## Technical Causes
The root causes include:
- Training data limitations
- Overfitting to patterns
- Lack of real-world grounding
- Statistical nature of prediction

## Common Examples
- Fake citations and references
- Non-existent historical events
- Incorrect mathematical calculations
- Made-up product features

## Prevention Strategies
Organizations can reduce hallucinations through:
- Better training data curation
- Fact-checking systems
- Human oversight
- Confidence scoring

## Conclusion
Understanding AI hallucinations is crucial for responsible AI deployment. While we can't eliminate them entirely, awareness and proper safeguards help minimize their impact."""
            
            demo_queries = ["why ai makes things up", "ai hallucination causes", "how to prevent ai errors", "machine learning mistakes"]
            
            st.session_state.demo_content = demo_content # Set content for the text_area
            st.session_state.demo_queries = "\n".join(demo_queries) # Set queries for the text_area
            st.success("✅ Demo content loaded! Scroll up to see the analysis.")
            st.rerun()

    # Footer
    st.markdown("---")
    st.markdown("""
    ### 🔍 About This Tool
    
    This SEO Content Embedding Analyzer uses **semantic similarity** techniques inspired by modern search engines. 
    Instead of simple keyword matching, it analyzes the **meaning** and **context** of your content using mathematical 
    vectors (embeddings) and cosine similarity.
    
    **Key Concepts:**
    - **Embeddings**: Mathematical representations of text meaning
    - **Cosine Similarity**: Measures how "similar" two pieces of text are in meaning
    - **Section Analysis**: Breaks down content to identify which parts work best for specific queries
    
    **Real-World Applications:**
    - Content gap analysis
    - Query-content alignment optimization  
    - Semantic SEO strategy development
    - Content performance prediction
    
    Built with ❤️ for SEO professionals who want to understand content at a deeper level.
    """)

if __name__ == "__main__":
    main()