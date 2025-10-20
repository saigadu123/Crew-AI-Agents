import os
from dotenv import load_dotenv
from crewai import Agent,Task,Crew,Process
from crewai_tools import SerperDevTool
from langchain_openai import ChatOpenAI

load_dotenv()

SERPER_API_KEY = os.getenv("SERPER_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

os.environ["SERPER_API_KEY"] = SERPER_API_KEY
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

search_tool = SerperDevTool()

llm = ChatOpenAI(model="gpt-3.5-turbo")

researcher = Agent(
    role = "Senior Researcher",
    goal = "Uncover groundbreaking technologies in {topic}",
    verbose=True,
    memory = True,
    backstory = (
        """ Driven by curiosity, You're at the forefront of
            innovation, eager to explore and share knowledge that could change the world.
        """
    ),
    tools = [search_tool],
    allow_delegation = True
)

writer = Agent(
    role = 'Writer',
    goal = 'Narrate compelling tech stories about {topic}',
    verbose = True,
    memory = True,
    backstory = (
        """With a flair for simplifying complex topics, you craft 
        engaging narratives that captivate and educate, bringing new 
        discoveries to light in an accessible manner
        """),
        tools = [search_tool],
        allow_delegation=False
    
)

research_task = Task(
    description=(
        "Identify the next big trend in {topic}."
        "Focus on identifing pros and cons and the overall narrative"
        "Your final report should clearly articulate the key points,"
        "Its market opportunities , and potential risks."
    ),
    expected_output = "A comprehensive 3 paragraphs long report on the latest AI trends.",
    tools = [search_tool],
    agent=researcher
)

writer_task = Task(
    description=(
        "compose an insightful article on {topic}"
        "Focus on the latest trends and how it's impacting the industry"
        "This article should be easy to understand , engaging and positive"
    ),
    expected_output = "A 4 paragraph article on {topic} advancements formatted as markdown",
    tools=[search_tool],
    agent=writer,
    async_execution=False,
    output_file = "new-blog-post.md"
)

crew = Crew(
    agents = [researcher,writer],
    tasks = [research_task,writer_task],
    process = Process.sequential
)

result = crew.kickoff(inputs={"topic":'AI in healthcare'})
print(result)