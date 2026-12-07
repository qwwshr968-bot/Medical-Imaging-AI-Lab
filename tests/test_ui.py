import json

import pytest
from streamlit.testing.v1 import AppTest
from src.imaging import ROOT
from src.experiment import config_text,fingerprint,read_baseline

@pytest.mark.parametrize("page",["工作台","病例浏览","数据准备","训练中心","模型评价","推理","标注比较","实验管理","系统日志"])
def test_page(page):
    at=AppTest.from_file(str(ROOT/"app.py"),default_timeout=120).run()
    if page=="病例浏览":
        from scripts.orientation_phantom import generate
        generate()
        at.session_state["case_collection"]="方向体模"
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception and not at.error
    assert at.title[0].value==page

def test_phantom_three_planes():
    from scripts.orientation_phantom import generate
    generate()
    at=AppTest.from_file(str(ROOT/"app.py"),default_timeout=120).run()
    at.session_state["case_collection"]="方向体模"
    at.sidebar.radio[0].set_value("病例浏览").run()
    collection=next(radio for radio in at.radio if radio.label=="病例集合")
    assert collection.value=="方向体模"
    for view in ["轴位","冠状位","矢状位"]:
        next(radio for radio in at.radio if radio.label=="切面").set_value(view).run()
        assert not at.exception and not at.error


def test_baseline_authorizes_exact_displayed_preprocessing(monkeypatch):
    from src import training

    launched=[]
    monkeypatch.setattr(training,"launch",lambda kind,cfg,*,authorized_sha256:
                        launched.append((kind,cfg,authorized_sha256)) or "captured")
    app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=120).run()
    app.sidebar.radio[0].set_value("数据准备").run()
    next(w for w in app.slider if w.label=="HU 截断").set_value((-100,200))
    next(w for w in app.number_input if w.label=="每病例每轮采样切片数").set_value(40).run()
    app.sidebar.radio[0].set_value("训练中心").run()
    next(w for w in app.selectbox if w.label=="实验类型").set_value("baseline").run()
    start=lambda: next(w for w in app.button if w.label=="开始训练")
    checkbox=lambda label: next(w for w in app.checkbox if w.label==label)
    assert start().disabled and app.code[1].value==config_text(read_baseline())
    checkbox("带入数据准备页的预处理修改").check().run()
    shown=json.loads(app.code[1].value)
    assert shown=={**read_baseline(),"hu":[-100,200],"slices_per_case":40}
    assert not app.exception and not app.error and app.table
    checkbox("我已授权按上方配置执行本次正式训练").check().run()
    assert start().disabled
    checkbox("我确认使用上表中的非方案参数").check().run()
    assert not start().disabled
    next(w for w in app.number_input if w.label=="Batch size").set_value(4).run()
    assert start().disabled and not launched
    checkbox("我已授权按上方配置执行本次正式训练").check().run()
    checkbox("我确认使用上表中的非方案参数").check().run()
    shown=json.loads(app.code[1].value)
    start().click().run()
    assert launched==[("baseline",shown,fingerprint(shown))]

