from flask import Flask, request, jsonify, render_template
import json
import random
from openai import OpenAI
from datetime import datetime

app = Flask(__name__)

class InvestmentAdvisorSystem:
    def __init__(self):
        # Define agent roles
        self.INVESTMENT_ANALYST = 'Investment Analyst'
        self.RISK_SPECIALIST = 'Risk Specialist'
        self.PORTFOLIO_MANAGER = 'Portfolio Manager'
        
        # Initialize OpenAI clients (DeepSeek and Qwen)
        self.client_deepseek = OpenAI(
            api_key="**",
            base_url="https://api.deepseek.com",
        )
        self.client_qwen = OpenAI(
            api_key="**",  # Replace with actual Qwen API key
            base_url="https://xx.aliyuncs.com/compatible-mode/v1",    # Replace with actual Qwen API URL
        )
        
        # Agent configurations
        self.agents = {
            self.INVESTMENT_ANALYST: {
                'name': self.INVESTMENT_ANALYST,
                'instructions': 'You are a senior investment analyst. Please analyze the features and market prospects of the following products in detail, paying special attention to recording product codes'
            },
            self.RISK_SPECIALIST: {
                'name': self.RISK_SPECIALIST,
                'instructions': 'You are a risk control expert. Please evaluate the risks of the following products and their suitability for the investor, paying special attention to recording product codes'
            },
            self.PORTFOLIO_MANAGER: {
                'name': self.PORTFOLIO_MANAGER,
                'instructions': 'You are a portfolio manager. Please propose asset allocation plans based on the analysis and risk assessment, which must include specific product codes and allocation percentages'
            }
        }
        
        # Proposal Agent group configuration (higher temperature)
        self.proposal_agents = [
            {
                'name': 'Proposal Agent-DeepSeek',
                'instructions': 'You are a client communication specialist. Please consolidate all analyses into a final recommendation report, which must include specific product codes, allocation percentages, and investment advice. Output a personalized report based on investor attributes, including easy-to-understand personalized investment narratives explaining portfolio performance, market influencing factors, and strategy recommendations. Output in markdown format',
                'temperature': 0.5,
                'model': 'deepseek-chat',
                'client': self.client_deepseek
            },
            {
                'name': 'Proposal Agent-Qwen',
                'instructions': 'You are a client communication specialist. Please consolidate all analyses into a final recommendation report, which must include specific product codes, allocation percentages, and investment advice. Output a personalized report based on investor attributes, including easy-to-understand personalized investment narratives explaining portfolio performance, market influencing factors, and strategy recommendations. Output in markdown format',
                'temperature': 0.5,
                'model': 'qwen-plus',
                'client': self.client_qwen
            }
        ]
        
        # Voting Agent group configuration (lower temperature + JSON format enforcement)
        self.vote_agents = [
            {
                'name': 'Voting Agent-DeepSeek',
                'instructions': 'You are an investment expert judge. Please rate (1-100 points) the following multiple investment proposal recommendations based on investor attributes, risk preferences, and proposal quality (clarity, rationality, personalization, etc.). You must strictly output in JSON format, including a "ratings" array where each element contains "proposal_index", "score", and "comment" fields.',
                'temperature': 0.1,
                'model': 'deepseek-chat',
                'client': self.client_deepseek,
                'response_format': { "type": "json_object" }
            },
            {
                'name': 'Voting Agent-Qwen',
                'instructions': 'You are an investment expert judge. Please rate (1-100 points) the following multiple investment proposal recommendations based on investor attributes, risk preferences, and proposal quality (clarity, rationality, personalization, etc.). You must strictly output in JSON format, including a "ratings" array where each element contains "proposal_index", "score", and "comment" fields.',
                'temperature': 0.1,
                'model': 'qwen-plus',
                'client': self.client_qwen,
                'response_format': { "type": "json_object" }
            }
        ]
        
        self.load_investor_data("merged_investment_data.json")

    def load_investor_data(self, filename):
        """Load investor data"""
        try:
            with open(filename, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.all_investors = data.get('results', [])
            print(f"Successfully loaded {len(self.all_investors)} investor records")
        except Exception as e:
            print(f"Error reading file: {e}")
            self.all_investors = []

    def get_random_investor(self):
        """Get random investor"""
        if not self.all_investors:
            return None
        return random.choice(self.all_investors)

    def generate_recommendation(self, investor_data):
        """Generate investment recommendation (proposal + voting process)"""
        print("\n" + "="*50)
        print("Starting investment recommendation process")
        print("="*50)
        
        investor = investor_data.get('investor', {})
        products = [mp.get('product', {}) for mp in investor_data.get('matched_products', [])]
        products = [p for p in products if p]
        
        if not investor or len(products) < 3:
            print("⚠️ Error: Incomplete investor data or fewer than 3 matched products")
            return None
        
        # Build investor profile
        investor_profile = f"""
        ### Detailed Investor Profile ###
        Name: {investor['name']}
        Age: {investor['age']}
        Occupation: {investor.get('occupation', 'Not specified')}
        Risk Level: {investor['risk_level']}/6 ({investor.get('risk_type', 'Not specified')})
        Net Worth: {investor.get('net_worth', 'Not specified')}
        Home Bias: {investor.get('home_bias', 'Not specified')}
        Investment Goals: {', '.join(investor.get('focus_areas', []))}
        Residence: {investor['region']} ({investor.get('country', 'Not specified')})
        """
        
        # ==================== 1. Build base prompt ====================
        base_prompt = f"""
        Create an investment plan for {investor['name']} (age {investor['age']}):
        {investor_profile}
        
        Candidate product list (pay special attention to product codes):
        """
        
        for i, product in enumerate(products, 1):
            base_prompt += f"\n{i}. {product['name']} (Code: {product['code']})"
            base_prompt += f"\n- Risk Rating: {product['risk_rating']}"
            base_prompt += f"\n- Investment Focus: {', '.join(product['tags'][:5])}"
            base_prompt += f"\n- Return Analysis: {product['return_analysis'][:128]}..."
            base_prompt += f"\n- Latest Market Analysis & Pricing Evaluation: {product['ai_pricing_analysis'][:360]}..."
        
        print("\n[Base prompt information]")
        print(base_prompt[:500] + "...")
        
        # ==================== 2. Call basic analysis Agents ====================
        analysis_results = {}
        previous_analysis = ""
        
        # Investment Analyst
        print("\n" + "-"*20)
        print("Calling Investment Analyst...")
        analyst_prompt = base_prompt + "\n\nPlease analyze the features and market prospects of each candidate product, must include product codes:"
        analyst_response = self._call_default_agent(
            agent_name=self.INVESTMENT_ANALYST,
            user_prompt=analyst_prompt
        )
        analysis_results[self.INVESTMENT_ANALYST] = analyst_response
        previous_analysis += f"\n\n{self.INVESTMENT_ANALYST}'s Analysis:\n{analyst_response}"
        
        # Risk Specialist
        print("\n" + "-"*20)
        print("Calling Risk Specialist...")
        risk_prompt = base_prompt + "\n\nPlease evaluate product risks and investor suitability, must include product codes:"
        risk_response = self._call_default_agent(
            agent_name=self.RISK_SPECIALIST,
            user_prompt=risk_prompt
        )
        analysis_results[self.RISK_SPECIALIST] = risk_response
        previous_analysis += f"\n\n{self.RISK_SPECIALIST}'s Evaluation:\n{risk_response}"
        
        # Portfolio Manager
        print("\n" + "-"*20)
        print("Calling Portfolio Manager...")
        portfolio_prompt = base_prompt + "\n\nPlease propose asset allocation plans from candidate products (must include product codes and specific percentages):"
        portfolio_response = self._call_default_agent(
            agent_name=self.PORTFOLIO_MANAGER,
            user_prompt=portfolio_prompt
        )
        analysis_results[self.PORTFOLIO_MANAGER] = portfolio_response
        previous_analysis += f"\n\n{self.PORTFOLIO_MANAGER}'s Plan:\n{portfolio_response}"
        
        # ==================== 3. Proposal Phase ====================
        print("\n" + "="*50)
        print("Starting Proposal Phase")
        print("="*50)
        
        # Build proposal prompt
        proposal_prompt = f"""
        Please generate a final investment recommendation report for {investor['name']}. The investment portfolio should only include candidate products and cash, with no more than 3 candidate products. Investor attributes:
        {investor_profile}
        
        Completed professional analyses:
        {previous_analysis}
        
        Report requirements:
        - Must include specific product codes and allocation percentages
        - Explain investment strategy in client-friendly language
        - Analyze expected returns and risks
        - Provide clear action recommendations
        - Report Author: AAA
        - Report Date: July 9, 2025
        - Output in Markdown format
        - all contents should be translate to English
        
        Example report format:
        # Investment Recommendation Report
        **Client Name**: {investor['name']}
        **Report Date**: July 9, 2025
        **Author**: AAA
        
        ## Portfolio Recommendation
        - Product A (Code: XXX): XX%
        - Product B (Code: YYY): XX%
        ...
        """
        
        # Generate multiple proposals in parallel
        proposals = []
        for agent_config in self.proposal_agents:
            print(f"\nCalling Proposal Agent: {agent_config['name']}")
            proposal = self._call_agent(
                agent_config=agent_config,
                user_prompt=proposal_prompt
            )
            proposals.append({
                'agent_name': agent_config['name'],
                'proposal': proposal
            })
            print(f"[{agent_config['name']}'s Proposal]\n{proposal[:500]}...")
        
        # ==================== 4. Voting Phase ====================
        print("\n" + "="*50)
        print("Starting Voting Phase")
        print("="*50)
        
        # Build voting prompt (includes all proposals)
        vote_prompt = f"""
        Please evaluate the following investor information and multiple investment proposals, rating each proposal (1-100 points) with brief comments.
        You must strictly output in JSON format, including a "ratings" array where each element contains:
        - "proposal_index": Proposal number (starting from 1)
        - "comment": Comment (20+ characters)
        - "score": Score (1-100 integer)
        
        
        Investor Information:
        {investor_profile}
        
        Proposal List:
        """
        
        for i, proposal in enumerate(proposals, 1):
            vote_prompt += f"\n\n===== Proposal {i} ({proposal['agent_name']}) ====="
            vote_prompt += f"\n{proposal['proposal']}"
        
        vote_prompt += f"""
        
        Example correct output format:
        {{
            "ratings": [
                {{
                    "proposal_index": 1,
                    "comment": "This proposal has good risk matching but explanations could be more detailed"
                    "score": int,
                    
                }},
                {{
                    "proposal_index": 2,
                    "comment": "Clear proposal structure, portfolio aligns well with client goals"
                    "score": int,
                    
                }}
            ]
        }}
        
        Please now output your ratings (JSON only, no other text or comments):
        """
        
        # Collect all voting results
        all_votes = []
        for agent_config in self.vote_agents:
            print(f"\nCalling Voting Agent: {agent_config['name']}")
            vote_result = self._call_agent(
                agent_config=agent_config,
                user_prompt=vote_prompt
            )
            print('vote_prompt:', vote_prompt)
            print('vote_result:', vote_result)
            print('*******************')
            
            # Robust JSON parsing
            parsed_result = self._parse_vote_result(vote_result, agent_config['name'], len(proposals))
            all_votes.append(parsed_result)
        
        # ==================== 5. Tally Voting Results ====================
        print("\n" + "="*50)
        print("Tallying Voting Results")
        print("="*50)
        
        # Calculate total scores and vote counts for each proposal
        proposal_scores = [0] * len(proposals)
        proposal_votes = [0] * len(proposals)
        
        for vote in all_votes:
            if 'ratings' in vote:
                for rating in vote['ratings']:
                    index = rating['proposal_index'] - 1
                    if 0 <= index < len(proposals):
                        proposal_scores[index] += rating['score']
                        proposal_votes[index] += 1
        
        # Calculate average scores
        avg_scores = []
        for i in range(len(proposals)):
            if proposal_votes[i] > 0:
                avg = proposal_scores[i] / proposal_votes[i]
            else:
                avg = 0
            avg_scores.append(avg)
        
        # Select best proposal
        best_index = avg_scores.index(max(avg_scores))
        best_proposal = proposals[best_index]
        
        print(f"Proposal scores: {avg_scores}")
        print(f"Best proposal: {best_proposal['agent_name']} (Score: {avg_scores[best_index]:.2f})")
        
        # ==================== 6. Return Final Results ====================
        print("\n" + "="*50)
        print("Investment Recommendation Process Completed")
        print("="*50)
        
        return {
            "investor_info": investor,
            "products": products[:5],
            "recommendation": best_proposal['proposal'],
            "proposals": [{
                'agent': p['agent_name'],
                'proposal': p['proposal'],
                'score': avg_scores[i]
            } for i, p in enumerate(proposals)],
            "voting_details": all_votes,
            "intermediate_results": {
                "analyst": analyst_response,
                "risk": risk_response,
                "portfolio": portfolio_response
            }
        }

    def _call_default_agent(self, agent_name, user_prompt):
        """Call default Agent (DeepSeek)"""
        agent_config = self.agents[agent_name]
        
        try:
            response = self.client_deepseek.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {
                        "role": "system",
                        "content": f"You are a member of a professional investment advisory team, serving as {agent_config['name']}. Your responsibility is: {agent_config['instructions']}. Please provide analysis in professional yet understandable language, ensuring accuracy and clarity. Pay special attention to recording product codes."
                    },
                    {
                        "role": "user",
                        "content": user_prompt
                    }
                ],
                temperature=0.3,
                max_tokens=3000
            )
            
            return response.choices[0].message.content
        
        except Exception as e:
            print(f"Error calling {agent_name}: {str(e)}")
            return f"Error during {agent_name} analysis: {str(e)}"
    
    def _call_agent(self, agent_config, user_prompt):
        """Call configured Agent (supports JSON format output)"""
        try:
            params = {
                "model": agent_config['model'],
                "messages": [
                    {
                        "role": "system",
                        "content": f"You are a member of a professional investment advisory team, serving as {agent_config['name']}. Your responsibility is: {agent_config['instructions']}"
                    },
                    {
                        "role": "user",
                        "content": user_prompt
                    }
                ],
                "temperature": agent_config['temperature'],
                "max_tokens": 3000
            }
            
            # Add response_format if configured
            if 'response_format' in agent_config:
                params["response_format"] = agent_config['response_format']
            
            response = agent_config['client'].chat.completions.create(**params)
            return response.choices[0].message.content
        
        except Exception as e:
            print(f"Error calling {agent_config['name']}: {str(e)}")
            # Return safe empty JSON structure for voting Agents
            if 'response_format' in agent_config:
                return json.dumps({"ratings": []})
            return f"Error during {agent_config['name']} processing: {str(e)}"
    
    def _parse_vote_result(self, raw_result, agent_name, num_proposals):
        """Parse voting results, ensuring valid data is returned"""
        try:
            # Try direct JSON parsing
            result = json.loads(raw_result)
            
            # Validate basic structure
            if not isinstance(result, dict) or 'ratings' not in result:
                raise ValueError("Missing ratings field")
            
            # Validate each rating item
            valid_ratings = []
            for rating in result.get('ratings', []):
                if not all(k in rating for k in ['proposal_index', 'score', 'comment']):
                    continue
                
                try:
                    index = int(rating['proposal_index']) - 1
                    score = int(rating['score'])
                    if 0 <= index < num_proposals and 1 <= score <= 100:
                        valid_ratings.append({
                            'proposal_index': index + 1,
                            'score': score,
                            'comment': str(rating['comment'])[:200]  # Limit comment length
                        })
                except (ValueError, TypeError):
                    continue
            
            return {
                'agent_name': agent_name,
                'ratings': valid_ratings,
                'status': 'success'
            }
            
        except json.JSONDecodeError:
            # Try extracting JSON from text
            start_idx = raw_result.find('{')
            end_idx = raw_result.rfind('}') + 1
            if start_idx != -1 and end_idx != 0:
                try:
                    return self._parse_vote_result(raw_result[start_idx:end_idx], agent_name, num_proposals)
                except:
                    pass
        
        except Exception as e:
            print(f"Error parsing {agent_name} voting results: {str(e)}")
        
        # Return error information
        return {
            'agent_name': agent_name,
            'error': 'Invalid voting result format',
            'raw_response': raw_result[:200] + "..." if len(raw_result) > 200 else raw_result,
            'status': 'error'
        }

advisor = InvestmentAdvisorSystem()

@app.route('/api/get_investor', methods=['GET'])
def get_investor():
    """Get random investor information"""
    investor_data = advisor.get_random_investor()
    if not investor_data:
        return jsonify({"error": "No investor data available"}), 404
    
    investor = investor_data.get('investor', {})
    products = [mp.get('product', {}) for mp in investor_data.get('matched_products', [])][:5]
    
    return jsonify({
        "investor": investor,
        "products": products
    })

@app.route('/api/generate_recommendation', methods=['POST'])
def api_generate_recommendation():
    """Generate investment recommendation"""
    data = request.json
    investor_data = data.get('investor_data')
    if not investor_data:
        return jsonify({"error": "No investor data provided"}), 400
    
    result = advisor.generate_recommendation(investor_data)
    if not result:
        return jsonify({"error": "Failed to generate recommendation"}), 500
    
    return jsonify(result)

@app.route('/')
def home():
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True, port=5000, host='0.0.0.0')