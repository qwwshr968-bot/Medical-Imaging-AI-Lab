from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
import nibabel as nib
import numpy as np
import streamlit as st
from .imaging import PLANES, arrays, plane, overlay, voxel_ml
from .ui_language import tr

@st.cache_resource(max_entries=1)
def read_case(ct, mask, stamps):
    return arrays(ct,mask)

def display(ct, mask=None, binary=False):
    paths = [p for p in (ct,mask) if p]
    orig, image, labels = read_case(ct,mask,tuple(p.stat().st_mtime_ns for p in paths))
    view = st.radio(tr("切面"),list(PLANES),horizontal=True,format_func=tr,key="case_plane")
    axis,left,right,top,bottom = PLANES[view]
    n = image.shape[axis]
    k = st.slider(tr("切片"),0,n-1,n//2,key=f"{ct.name}-{view}") if n>1 else 0
    preset = st.selectbox(tr("CT 窗"),["腹部软组织","肝窗","肺窗","骨窗"],format_func=tr,key="ct_window")
    level,width = {"腹部软组织":(50,400),"肝窗":(65,150),"肺窗":(-600,1500),"骨窗":(400,1800)}[preset]
    a,b = st.columns(2)
    level = a.number_input(tr("窗位 HU"),value=level,key="level"+preset)
    width = b.number_input(tr("窗宽 HU"),min_value=1,value=width,key="width"+preset)
    layers = []
    alpha = .4
    contour = False
    if labels is not None:
        alpha = st.slider(tr("标签透明度"),0.,1.,.4)
        contour = st.checkbox(tr("仅显示轮廓"))
        classes=[(1,"整体肝脏","#3cc69c")] if binary else [(1,"肝脏","#3cc69c"),(2,"肿瘤","#eb5d48")]
        for code,name,color in classes:
            a,b = st.columns(2)
            visible = a.checkbox(tr(name),value=True)
            selected = b.color_picker(tr(name)+tr("颜色"),color)
            if visible:
                layers.append((plane(labels,view,k)==code,selected))
    fig = Figure(figsize=(6,4))
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    axes = [i for i in range(3) if i!=axis]
    spacing = nib.affines.voxel_sizes(nib.as_closest_canonical(orig).affine)
    ax.imshow(overlay(plane(image,view,k),layers,level,width,alpha,contour),aspect=spacing[axes[1]]/spacing[axes[0]])
    ax.set(xlabel=f"{left}   ←     →   {right}",ylabel=f"{bottom}   ←     →   {top}",title=f"{top} ↑")
    ax.set_xticks([])
    ax.set_yticks([])
    st.pyplot(fig)
    fig.clear()
    st.write({tr("原始尺寸"):orig.shape,tr("间距"):nib.affines.voxel_sizes(orig.affine).tolist(),
              tr("方向"):nib.aff2axcodes(orig.affine),tr("原点 RAS"):orig.affine[:3,3].tolist()})
    st.dataframe(orig.affine)
    if labels is not None:
        counts = np.bincount(labels.ravel(),minlength=3)
        st.write({tr("整体肝脏 mL"):round(counts[1:].sum()*voxel_ml(orig),2)})
        if not binary:
            st.write({tr("肝实质 mL"):round(counts[1]*voxel_ml(orig),2),tr("肿瘤 mL"):round(counts[2]*voxel_ml(orig),2)})

