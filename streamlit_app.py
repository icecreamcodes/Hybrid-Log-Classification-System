import streamlit as st
import pandas as pd
from classify import classify
import time

# Set page config
st.set_page_config(
    page_title="Hybrid Log Classification System",
    layout="wide"
)

# Main title
st.title("Hybrid Log Classification System")
st.markdown("---")

# Main content area
col1, col2 = st.columns([1, 2])

with col1:
    st.header("Upload Log File")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=['csv'],
        help="Upload a CSV file with 'source' and 'log_message' columns"
    )
    
    # Sample data section with real examples
    st.subheader("Sample Data Format")
    sample_data = {
        'source': ['ModernCRM', 'BillingSystem', 'AnalyticsEngine', 'ModernHR', 'ThirdPartyAPI', 'LegacyCRM'],
        'log_message': [
            'nova.osapi_compute.wsgi.server [req-b9718cd8-f65e] 10.11.10.1 "GET /v2/servers/detail HTTP/1.1" status: 200',
            'Multiple login failures occurred on user 9052 account',
            'Unauthorized access to data was attempted',
            'User User395 logged in successfully',
            'System reboot initiated by user User243',
            'API endpoint getCustomerDetails is deprecated and will be removed in version 3.2'
        ]
    }
    sample_df = pd.DataFrame(sample_data)
    st.dataframe(sample_df, use_container_width=True)
    
    # Download sample CSV
    csv_sample = sample_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download Sample CSV",
        data=csv_sample,
        file_name="sample_logs.csv",
        mime="text/csv"
    )

with col2:
    if uploaded_file is not None:
        try:
            # Read the uploaded CSV into a DataFrame
            df = pd.read_csv(uploaded_file)
            
            # Validate columns
            required_columns = {'source', 'log_message'}
            if not required_columns.issubset(df.columns):
                st.error(f"CSV must contain required columns: {', '.join(required_columns)}")
                st.stop()
            
            # Show original data info
            st.success(f"File uploaded successfully! Found {len(df)} log entries.")
            
            # Display basic info about the dataset
            col_info1, col_info2 = st.columns(2)
            with col_info1:
                st.metric("Total Logs", len(df))
            with col_info2:
                st.metric("Unique Sources", df['source'].nunique())
            
            # Show source distribution
            st.subheader("Source Distribution")
            source_counts = df['source'].value_counts()
            st.bar_chart(source_counts)
            
            # Show original data preview
            st.subheader("Data Preview")
            st.dataframe(df.head(10), use_container_width=True)
            
            # Classification section
            st.subheader("Classification")
            
            if st.button("Classify Logs", type="primary"):
                # Create progress bar
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                with st.spinner("Classifying logs using hybrid approach..."):
                    status_text.text("Starting classification process...")
                    progress_bar.progress(10)
                    
                    # Prepare data for classification
                    logs_data = list(zip(df["source"], df["log_message"]))
                    progress_bar.progress(20)
                    
                    status_text.text("Running cascading classification...")
                    # Perform classification
                    start_time = time.time()
                    labels = classify(logs_data)
                    end_time = time.time()
                    
                    progress_bar.progress(80)
                    
                    # Add results to dataframe
                    df_results = df.copy()
                    df_results["predicted_label"] = labels
                    
                    progress_bar.progress(100)
                    status_text.text(f"Classification completed in {end_time - start_time:.2f} seconds!")
                    
                    time.sleep(1)  # Brief pause to show completion
                    progress_bar.empty()
                    status_text.empty()
                
                st.success("Classification completed!")
                
                # Show classification results
                st.subheader("Classification Results")
                st.dataframe(df_results, use_container_width=True)
                
                # Show classification statistics
                st.subheader("Classification Statistics")
                
                col_stats1, col_stats2 = st.columns(2)
                
                with col_stats1:
                    # Classification distribution
                    st.write("**Label Distribution:**")
                    label_counts = df_results['predicted_label'].value_counts()
                    st.bar_chart(label_counts)
                
                with col_stats2:
                    # Classification method breakdown (approximation based on source)
                    st.write("**Classification Method Used:**")
                    method_stats = {
                        'Regex': len(df_results[df_results['source'] != 'LegacyCRM']) * 0.3,  # Approximation
                        'BERT': len(df_results[df_results['source'] != 'LegacyCRM']) * 0.7,   # Approximation  
                        'LLM': len(df_results[df_results['source'] == 'LegacyCRM'])
                    }
                    method_df = pd.DataFrame(list(method_stats.items()), columns=['Method', 'Count'])
                    st.bar_chart(method_df.set_index('Method'))
                
                # Detailed breakdown
                st.subheader("Detailed Analysis")
                
                # Group by source and label
                breakdown = df_results.groupby(['source', 'predicted_label']).size().reset_index(name='count')
                pivot_table = breakdown.pivot(index='source', columns='predicted_label', values='count').fillna(0)
                st.write("**Source vs Label Breakdown:**")
                st.dataframe(pivot_table, use_container_width=True)
                
                # Download results
                csv_results = df_results.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="Download Classified Results",
                    data=csv_results,
                    file_name="classified_logs.csv",
                    mime="text/csv"
                )
                
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")
            st.write("Please ensure your CSV file has the correct format and contains the required columns.")
    else:
        st.info("Please upload a CSV file to begin log classification.")