"""Optional read-only Blender test. Execute in Blender's Python console or background mode after opening a project copy.
Checks actual mesh islands and a complete telescope, without saving or changing the scene.
"""
import math
import sys
import bpy
import numpy as np

def mesh_arrays(obj,space):
    ctx=bpy.context.evaluated_depsgraph_get()
    sample=obj.evaluated_get(ctx)
    mesh=sample.data
    transform=np.asarray(space.matrix_world.inverted() @ sample.matrix_world) if space else np.asarray(sample.matrix_world)
    coords=np.array([tuple(v.co) for v in mesh.vertices])
    return coords @ transform[:3,:3].T + transform[:3,3], [tuple(e.vertices) for e in mesh.edges]

def components(items,edges):
    group={i:[] for i in range(len(items))}
    for a,b in edges:
        group[a].append(b)
        group[b].append(a)
    found=set()
    for n in group:
        if n in found:
            continue
        queue=[n]
        found.add(n)
        for i in queue:
            for j in group[i]:
                if j not in found:
                    queue.append(j)
                    found.add(j)
        yield items[queue,:]

def check(condition,where):
    if not condition:
        raise ValueError("CHECK FAILED - "+where)

def inspect(alternate=False):
    sc=bpy.context.scene
    bank=sc.objects["ROOF_LouvreBank"]
    check(any(m.type=="NODES" for m in bank.modifiers),"retain roof node graph")
    blades=sorted(components(*mesh_arrays(bank,None)),key=lambda v:v[:,0].mean())
    count,angle,tilt=(25,-26.,32.)if alternate else(31,18.,math.degrees(.294))
    check(len(blades)==count,"blade count")
    errors=[]
    for n,p in enumerate(blades):
        origin=.5*(p.min(0)+p.max(0))
        check(np.allclose(origin,[-5.28+n*10.56/(count-1),0,8.46],atol=.0001,rtol=0),"spacing and height")
        check(abs(p[:,1].max()-p[:,1].min()-15.84)<.0001,"length")
        xz=(p-origin)[:,[0,2]]
        # For a rounded rectangular section, the longest principal axis follows the depth of a slat.
        _,v=np.linalg.eigh(xz.T@xz)
        a=v[:,-1]
        if a[1]<0:
            a=-a
        deg=math.degrees(math.atan2(a[0],a[1]))
        errors.append(abs(deg-angle))
    check(max(errors)<.15,"signed louvre inclination")
    print("Blades",len(blades),"max error deg",max(errors))

    optic=sc.objects["OPTIC_Tilt"]
    station=sc.objects["STATION_03"]
    check(len(optic.children)==6 and optic.parent.parent==station,"telescope parenting")
    tube=np.vstack([mesh_arrays(obj,station)[0] for obj in optic.children])
    direction=np.asarray(optic.matrix_world)[:3,0]
    axis=math.degrees(math.asin(direction[2]/np.linalg.norm(direction)))
    check(abs(axis-tilt)<.1,"elevation")
    check(np.max(abs(tube[:,0]))<.741 and np.max(abs(tube[:,1]))<.644,"side clearances")
    height=tube[:,2].max()
    check(2.441-height>.185,"overhead clearance")
    check(abs(height-(2.24761 if alternate else 2.13131))<.0005,"assembly geometry")
    print("Scope elevation",axis,"clearance",2.441-height)

    for id in ["W_Tread","E_Tread"]:
        tread=sc.objects[id]
        check(any(m.type=="ARRAY" for m in tread.modifiers),id+" array")
        steps=list(components(*mesh_arrays(tread,None)))
        check(len(steps)==24,id+" step count")
        levels=sorted(p[:,2].max()for p in steps)
        check(np.allclose(levels,[.16*(k+1)for k in range(24)],rtol=0,atol=.0001),id+" landings")
    print("MERIDIAN PASS", "alternate" if alternate else "original")

if __name__=="__main__":
    inspect("--" in sys.argv and "alternate" in sys.argv[sys.argv.index("--")+1:])

