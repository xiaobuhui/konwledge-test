import logging

import json
from langgraph.constants import END
from langgraph.graph import StateGraph

from knowledge.processor.import_processor.base import setup_logging
from knowledge.processor.import_processor.nodes.node_bge_embedding import NodeBGEEmbedding
from knowledge.processor.import_processor.nodes.node_document_split import NodeDocumentSplit
from knowledge.processor.import_processor.nodes.node_entry import NodeEntry
from knowledge.processor.import_processor.nodes.node_import_milvus import NodeImportMilvus
from knowledge.processor.import_processor.nodes.node_item_name_recognition import NodeItemNameRecognition
from knowledge.processor.import_processor.nodes.node_md_img import NodeMDImg
from knowledge.processor.import_processor.nodes.node_pdf_to_md import NodePDFToMD
from knowledge.processor.import_processor.state import ImportGraphState


class KBImportWorkflow:
    """
    知识库导入工作流
    """

    # 初始化工作流
    def __init__(self,node=None):
        #定义图的属性
        self._compiled_graph = None

    # 我们不能每次都new一个新图，要用一个全局的图，此注解可以把
    # 方法伪装成类的属性，我们每次get即可
    @property
    def graph(self):
        """
        返回图实例
        """
        logging.info("获取图实例")
        if self._compiled_graph is None:
            self._compiled_graph = self._build_graph()
        return self._compiled_graph

    #削弱版的@Classmethod,也可以直接调用但是不能调用该类的属性
    @staticmethod
    def route_after_entry(state: ImportGraphState) -> str:
        """
        入口节点后的条件路由函数
        :param state: 当前状态
        :return: 下一个节点名称
        """
        #入口节点有一个方法会判断是PDF还是Markdown文件
        if state.get("is_pdf_read_enabled"):
            return "node_pdf_to_md"
        elif state.get("is_md_read_enabled"):
            return "node_md_img"
        else:
            return END


    # 构建图
    def _build_graph(self):
        """
        创建图结构
        :return: 编译后的图
        """

        #1.初始化langgraph状态图
        graph = StateGraph(ImportGraphState)

        #2.注册节点到工作量
        graph.add_node("node_entry",NodeEntry())
        graph.add_node("node_pdf_to_md", NodePDFToMD())
        graph.add_node("node_md_img", NodeMDImg())
        graph.add_node("node_document_split", NodeDocumentSplit())
        graph.add_node("node_item_name_recognition", NodeItemNameRecognition())
        graph.add_node("node_bge_embedding", NodeBGEEmbedding())
        graph.add_node("node_import_milvus", NodeImportMilvus())

        #3.设置入口节点
        graph.set_entry_point("node_entry")

        #4.注册条件边
        graph.add_conditional_edges(
            "node_entry",
            #这里是我们自定义的路由方法，会返回一个值
            self.route_after_entry,
            #K:V,会根据路由函数的返回值来和K比较，相同就去对应的V节点
            {
                # key：路由函数的返回值，value:节点的名字
                "node_md_img": "node_md_img",
                "node_pdf_to_md": "node_pdf_to_md",
                END: END
            }
        )

        #5.注册顺序边
        graph.add_edge("node_pdf_to_md", "node_md_img")
        graph.add_edge("node_md_img", "node_document_split")
        graph.add_edge("node_document_split", "node_item_name_recognition")
        graph.add_edge("node_item_name_recognition", "node_bge_embedding")
        graph.add_edge("node_bge_embedding", "node_import_milvus")
        graph.add_edge("node_import_milvus", END)

        #6.编译工作流
        graph_compile=graph.compile()

        return graph_compile

    #根据节点信息来判断是否用流式输出
    def run(self, state: ImportGraphState, stream: bool = False):
        """
        统一执行入口，支持切换invoke/stream
        :param state: 初始状态
        :param stream: 是否流式输出
        :return: 执行结果
        """
        #是流式输出，返回一个迭代器，for循环才会执行
        if stream:
            return self.graph.stream(state, stream_mode="values")
        else:
            return self.graph.invoke(state)

"""
用来在当前这个类运行代码的，每个.py文件都会被定义一个__name__变量
如果在当前文件运行，__name__会等于__main__从而直接运行
如果`main_graph.py` 只是一个被拿来用的模块，
它的 `__name__` 会是它的模块名字也就是`main_graph`
"""
if __name__ == "__main__":

    # 启用日志
    setup_logging()

    #实例化工作流类
    workflow = KBImportWorkflow()
    #获取图实例
    #graph=workflow.graph
    init_state = {"import_file_path": r"F:\H3C.pdf"}

    # 方式1：实例化后使用（推荐方式，可复用）
    for event in workflow.run(init_state, stream=False):
        print(f"state: {event}")

    # 方式2：非流式执行
    # final_state = workflow.run(init_state, stream=False)
    # print(json.dumps(final_state, ensure_ascii=False, indent=4))

    # 打印编译后的图结构
    workflow.graph.get_graph().print_ascii()
