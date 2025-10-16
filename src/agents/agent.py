from .planner import Planner
from .researcher import Researcher
from .formatter import Formatter
from .coder import Coder
from .action import Action
from .internal_monologue import InternalMonologue
from .answer import Answer
from .runner import Runner
from .feature import Feature
from .patcher import Patcher
from .reporter import Reporter
from .decision import Decision

from src.project import ProjectManager
from src.state import AgentState
from src.logger import Logger
from src.config import Config

from src.bert.sentence import SentenceBert
from src.browser.search import BingSearch, GoogleSearch, DuckDuckGoSearch
from src.browser import Browser
from src.browser import start_interaction
from src.filesystem import ReadCode
from src.services import Netlify
from src.documenter.pdf import PDF

import json
import time
import platform
import tiktoken
import asyncio

from src.socket_instance import emit_agent


class Agent:
    def __init__(self, base_model: str, search_engine: str, project_name: str):
        if not base_model:
            raise ValueError("base_model is required")

        self.logger = Logger()
        self.config = Config()
        self.base_model = base_model
        self.project_name = project_name

        self.collected_context_keywords = []

        self.planner = Planner(base_model=base_model)
        self.researcher = Researcher(base_model=base_model)
        self.formatter = Formatter(base_model=base_model)
        self.coder = Coder(base_model=base_model)
        self.action = Action(base_model=base_model)
        self.internal_monologue = InternalMonologue(base_model=base_model)
        self.answer = Answer(base_model=base_model)
        self.runner = Runner(base_model=base_model)
        self.feature = Feature(base_model=base_model)
        self.patcher = Patcher(base_model=base_model)
        self.reporter = Reporter(base_model=base_model)
        self.decision = Decision(base_model=base_model)

        self.project_manager = ProjectManager()
        self.agent_state = AgentState()
        self.engine = search_engine
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def get_or_create_event_loop(self) -> asyncio.AbstractEventLoop:
        try:
            return asyncio.get_event_loop()
        except RuntimeError as ex:
            if "There is no current event loop in thread" in str(ex):
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                return asyncio.get_event_loop()

    async def open_page(self, url):
        browser = await Browser().start()

        await browser.go_to(url)
        _, raw = await browser.screenshot(self.project_name)
        data = await browser.extract_text()
        await browser.close()

        return browser, raw, data

    async def search_queries(self, queries: list) -> dict:
        results = {}

        if self.engine == "bing":
            web_search = BingSearch()
        elif self.engine == "google":
            web_search = GoogleSearch()
        else:
            web_search = DuckDuckGoSearch()

        self.logger.info(f"Search Engine :: {self.engine}")

        for query in queries:
            query = query.strip().lower()

            web_search.search(query)
            link = web_search.get_first_link()

            if not link:
                continue

            _, raw, data = await self.open_page(link)
            emit_agent("screenshot", {"data": raw, "project_name": self.project_name}, False)
            results[query] = self.formatter.execute(data, self.project_name)
            self.logger.info(f"Got the search results for: {query}")

        return results

    def update_contextual_keywords(self, sentence: str):
        keywords = SentenceBert(sentence).extract_keywords()
        for keyword in keywords:
            self.collected_context_keywords.append(keyword[0])
        return self.collected_context_keywords

    def make_decision(self, prompt: str):
        decision = self.decision.execute(prompt, self.project_name)

        for item in decision:
            function = item["function"]
            args = item["args"]
            reply = item["reply"]

            self.project_manager.add_message_from_devika(self.project_name, reply)

            if function == "git_clone":
                url = args["url"]
                # Implement git clone functionality here

            elif function == "generate_pdf_document":
                user_prompt = args["user_prompt"]
                markdown = self.reporter.execute([user_prompt], "", self.project_name)
                PDF().markdown_to_pdf(markdown, self.project_name)
                project_name_space_url = self.project_name.replace(" ", "%20")
                pdf_download_url = f"{self.config.get_config()['SERVER']['HOST']}:{self.config.get_config()['SERVER']['PORT']}/api/download-project-pdf?project_name={project_name_space_url}"
                response = f"I have generated the PDF document. You can download it from here: {pdf_download_url}"
                self.project_manager.add_message_from_devika(self.project_name, response)

            elif function == "browser_interaction":
                user_prompt = args["user_prompt"]
                start_interaction(self.base_model, user_prompt, self.project_name)

            elif function == "coding_project":
                user_prompt = args["user_prompt"]
                plan = self.planner.execute(user_prompt, self.project_name)
                research = self.researcher.execute(plan, self.collected_context_keywords, self.project_name)
                loop = self.get_or_create_event_loop()
                search_results = loop.run_until_complete(self.search_queries(research["queries"]))
                code = self.coder.execute(
                    step_by_step_plan=plan,
                    user_context=research["ask_user"],
                    search_results=search_results,
                    project_name=self.project_name
                )
                self.coder.save_code_to_project(code, self.project_name)

    def subsequent_execute(self, prompt: str):
        self.project_manager.add_message_from_user(self.project_name, prompt)
        os_system = platform.platform()
        self.agent_state.set_agent_active(self.project_name, True)
        conversation = self.project_manager.get_all_messages_formatted(self.project_name)
        code_markdown = ReadCode(self.project_name).code_set_to_markdown()
        response, action = self.action.execute(conversation, self.project_name)
        self.project_manager.add_message_from_devika(self.project_name, response)

        if action == "answer":
            response = self.answer.execute(
                conversation=conversation,
                code_markdown=code_markdown,
                project_name=self.project_name
            )
            self.project_manager.add_message_from_devika(self.project_name, response)
        elif action == "run":
            project_path = self.project_manager.get_project_path(self.project_name)
            self.runner.execute(
                conversation=conversation,
                code_markdown=code_markdown,
                os_system=os_system,
                project_path=project_path,
                project_name=self.project_name
            )
        elif action == "deploy":
            deploy_metadata = Netlify().deploy(self.project_name)
            deploy_url = deploy_metadata["deploy_url"]
            response = {"message": "Done! I deployed your project on Netlify.", "deploy_url": deploy_url}
            self.project_manager.add_message_from_devika(self.project_name, json.dumps(response, indent=4))
        elif action == "feature":
            code = self.feature.execute(
                conversation=conversation,
                code_markdown=code_markdown,
                system_os=os_system,
                project_name=self.project_name
            )
            self.feature.save_code_to_project(code, self.project_name)
        elif action == "bug":
            code = self.patcher.execute(
                conversation=conversation,
                code_markdown=code_markdown,
                commands=None,
                error=prompt,
                system_os=os_system,
                project_name=self.project_name
            )
            self.patcher.save_code_to_project(code, self.project_name)
        elif action == "report":
            markdown = self.reporter.execute(conversation, code_markdown, self.project_name)
            PDF().markdown_to_pdf(markdown, self.project_name)
            project_name_space_url = self.project_name.replace(" ", "%20")
            pdf_download_url = f"{self.config.get_config()['SERVER']['HOST']}:{self.config.get_config()['SERVER']['PORT']}/api/download-project-pdf?project_name={project_name_space_url}"
            response = f"I have generated the PDF document. You can download it from here: {pdf_download_url}"
            self.project_manager.add_message_from_devika(self.project_name, response)

        self.agent_state.set_agent_active(self.project_name, False)
        self.agent_state.set_agent_completed(self.project_name, True)

    def execute(self, prompt: str):
        if self.project_name:
            self.project_manager.add_message_from_user(self.project_name, prompt)

        self.agent_state.create_state(project=self.project_name)
        plan = self.planner.execute(prompt, self.project_name)
        planner_response = self.planner.parse_response(plan)
        reply = planner_response["reply"]
        focus = planner_response["focus"]
        plans = planner_response["plans"]

        self.project_manager.add_message_from_devika(self.project_name, reply)
        self.project_manager.add_message_from_devika(self.project_name, json.dumps(plans, indent=4))
        self.update_contextual_keywords(focus)
        internal_monologue = self.internal_monologue.execute(current_prompt=plan, project_name=self.project_name)
        new_state = self.agent_state.new_state()
        new_state["internal_monologue"] = internal_monologue
        self.agent_state.add_to_current_state(self.project_name, new_state)
        research = self.researcher.execute(plan, self.collected_context_keywords, project_name=self.project_name)
        queries = research["queries"]
        queries_combined = ", ".join(queries)
        ask_user = research["ask_user"]

        if (queries and len(queries) > 0) or ask_user != "":
            self.project_manager.add_message_from_devika(
                self.project_name,
                f"I am browsing the web to research the following queries: {queries_combined}."
                f"\n If I need anything, I will make sure to ask you."
            )
        if not queries and len(queries) == 0:
            self.project_manager.add_message_from_devika(
                self.project_name,
                "I think I can proceed without searching the web."
            )

        ask_user_prompt = "Nothing from the user."
        if ask_user != "" and ask_user is not None:
            self.project_manager.add_message_from_devika(self.project_name, ask_user)
            self.agent_state.set_agent_active(self.project_name, False)
            got_user_query = False
            while not got_user_query:
                self.logger.info("Waiting for user query...")
                latest_message_from_user = self.project_manager.get_latest_message_from_user(self.project_name)
                validate_last_message_is_from_user = self.project_manager.validate_last_message_is_from_user(self.project_name)
                if latest_message_from_user and validate_last_message_is_from_user:
                    ask_user_prompt = latest_message_from_user["message"]
                    got_user_query = True
                    self.project_manager.add_message_from_devika(self.project_name, "Thanks! 🙌")
                time.sleep(5)

        self.agent_state.set_agent_active(self.project_name, True)

        loop = self.get_or_create_event_loop()
        if queries and len(queries) > 0:
            search_results = loop.run_until_complete(self.search_queries(queries))
        else:
            search_results = {}

        code = self.coder.execute(
            step_by_step_plan=plan,
            user_context=ask_user_prompt,
            search_results=search_results,
            project_name=self.project_name
        )
        self.coder.save_code_to_project(code, self.project_name)
        self.agent_state.set_agent_active(self.project_name, False)
        self.agent_state.set_agent_completed(self.project_name, True)
        self.project_manager.add_message_from_devika(
            self.project_name,
            "I have completed the my task. \n"
            "if you would like me to do anything else, please let me know. \n"
        )
