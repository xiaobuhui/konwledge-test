# processor/import_processor/nodes/node_entry.py
from knowledge.processor.import_processor.base import BaseNode
from knowledge.processor.import_processor.state import ImportGraphState


class NodeEntry(BaseNode):
    """
    入口节点：任务分发
    """
#给这个节点类起一个唯一标识名字，值就是字符串 `node_entry`
    name = "node_entry"
#`self` 代表这个节点实例本身,也就是NodeEntry类
    def process(self, state: ImportGraphState):


        return state
