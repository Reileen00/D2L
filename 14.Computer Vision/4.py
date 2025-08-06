import torch
from d2l import torch as d2l

def multibox_prior(data,sizes,ratios):
    in_height,in_width=data.shape[-2:]
    device,num_sizes,num_ratios=data.device,len(sizes),len(ratios)
    boxes_per_pixel = (num_sizes+num_ratios+1)
    size_tensor = torch.tensor(sizes,device=device)
    ratio_tensor = torch.tensor(ratios,device=device)
    offset_h,offset_w = 0.5,0.5
    steps_h = 1.0/in_height
    steps_w = 1.0/in_width

    center_h = (torch.arange(in_height,device=device)+offset_h)*steps_h
    center_w = (torch.arange(in_width,device=device)+offset_w)*steps_w
    shift_y,shift_x = torch.meshgrid(center_h,center_w,indexing='ij')
    shift_y,shift_x = shift_y.reshape(-1),shift_x.reshape(-1)

    w=torch.cat((size_tensor*torch.sqrt(ratio_tensor[0]),sizes[0]*torch.sqrt(ratio_tensor[1:])))*in_height/in_width
    h=torch.cat((size_tensor*torch.sqrt(ratio_tensor[0]),sizes[0]*torch.sqrt(ratio_tensor[1:])))

    anchor_manipulation = torch.stack((-w,-h,w,h)).T.repeat(in_height*in_width,1)/2
    out_grid = torch.stack([shift_x,shift_y,shift_x,shift_y],dim=1).repeat_interleave(boxes_per_pixel,dim=0)
    output = out_grid + anchor_manipulation
    return output.unsqueeze(0)

def show_bboxes(axes,bboxes,labels=None,colors=None):
    def mak_list(obj,default_values=None):
        if obj is None:
            obj = default_values
        elif not isinstance(obj,(list,tuple)):
            obj=[obj]
        return obj
    labels = make_list(labels)
    colors = make_list(colors,['b','g','r','m','c'])
    for i,bbox in enumerate(bboxes):
        color = colors[i%len(colors)]
        rect = d2l.bbox_to_rect(bbox.detach().numpy(),color)
        axes.add_patch(rect)
        if labels and len(labels)>i:
            text_color = 'k' if color == 'w' else 'w'
            axes.text(rect.xy[0],rect.xy[1],labels[i],va='center',ha='center',fontsize=9,color=text_color,bbox=dict(facecolor=color,lw=0))

#@save
def box_iou(boxes1,boxes2):
    box_area = lambda boxes:((boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1]))
    areas1 = box_area(boxes1)
    areas2 = box_area(boxes2)
    inter_upperlefts = torch.max(boxes1[:,None,:2],boxes2[:,:2])
    inter_lowerrights = torch.min(boxes1[:,None,2:],boxes2[:,2:])
    inters = (inter_lowerrights - inter_upperlefts).clamp(min=0)
    inter_areas = inters[:,:,0]*inters[:,:,1]
    union_areas = areas1[:,None] + areas2 - inter_areas
    return inter_areas/union_areas

#@save
def assign_anchor_to_bbox(ground_truth,anchors,device,iou_threshold=0.5):
    num_anchors,num_gt_boxes = anchors.shape[0],ground_truth.shape[0]
    jaccard = box_iou(anchors,ground_truth)
    anchors_bbox_map = torch.utils((num_anchors,),-1,dtype=torch.long,device=device)
    max_ious,indices = torch.max(jaccard,dim=1)
    anc_i = torch.nonzero(max_ious >= iou_threshold).reshape(-1)
    box_j = indices[max_ious >= iou_threshold]
    anchors_bbox_map[anc_i] = box_j
    col_discard = torch.full((num_anchors,),-1)
    row_discard = torch.full((num_gt_boxes,),-1)