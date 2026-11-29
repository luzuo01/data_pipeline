"""Install an original mechanical pipette and fixture in GenieSimAssets."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from pxr import Gf, Sdf, UsdGeom, UsdPhysics

from install_chemlab_assets import bounds, register, stage_at, translate, write


TOOL = 'chemlab_demo_pipette'
RACK = 'chemlab_demo_pipette_rack'
TRAVEL = .010
SEAT = .052


def mesh_box(stage, path, center, size, color):
    box = UsdGeom.Mesh.Define(stage,path)
    x,y,z = [value/2 for value in size]
    box.CreatePointsAttr([(-x,-y,-z),(x,-y,-z),(x,y,-z),(-x,y,-z),
                          (-x,-y,z),(x,-y,z),(x,y,z),(-x,y,z)])
    box.CreateFaceVertexCountsAttr([4]*6)
    box.CreateFaceVertexIndicesAttr([0,3,2,1,4,5,6,7,0,1,5,4,1,2,6,5,2,3,7,6,3,0,4,7])
    box.CreateSubdivisionSchemeAttr('none')
    box.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    prim = box.GetPrim()
    translate(prim, center)
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('convexHull')
    offset = prim.CreateAttribute('physxCollision:contactOffset',Sdf.ValueTypeNames.Float)
    offset.Set(.0006)
    return prim


def body(stage,path,mass):
    prim = UsdGeom.Xform.Define(stage,path).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
    return prim


def tool(stage):
    entity = body(stage,'/Asset/entity',.095)
    mesh_box(stage,'/Asset/entity/handle',(0,0,0),(.101,.035,.036),(.89,.90,.94))
    mesh_box(stage,'/Asset/entity/barrel',(.059,0,0),(.025,.022,.023),(.22,.36,.61))
    mesh_box(stage,'/Asset/entity/tip',(.081,0,0),(.026,.009,.008),(.55,.65,.80))
    actuator = body(stage,'/Asset/plunger',.018)
    translate(actuator,(-.063,0,0))
    mesh_box(stage,'/Asset/plunger/button',(0,0,0),(.012,.032,.028),(.19,.56,.41))
    joint = UsdPhysics.PrismaticJoint.Define(stage,'/Asset/PlungerJoint')
    joint.CreateBody0Rel().SetTargets([entity.GetPath()])
    joint.CreateBody1Rel().SetTargets([actuator.GetPath()])
    joint.CreateLocalPos0Attr(Gf.Vec3f(-.063,0,0))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0,0,0))
    joint.CreateAxisAttr('X')
    joint.CreateLowerLimitAttr(0.)
    joint.CreateUpperLimitAttr(TRAVEL)
    joint.CreateCollisionEnabledAttr(False)
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(),'linear')
    drive.CreateTypeAttr('force')
    drive.CreateTargetPositionAttr(0.)
    drive.CreateStiffnessAttr(140.)
    drive.CreateDampingAttr(3.0)
    return entity


def rack(stage):
    entity = UsdGeom.Xform.Define(stage,'/Asset/entity').GetPrim()
    color = (.24,.36,.49)
    mesh_box(stage,'/Asset/entity/seat',(.034,0,SEAT/2),(.172,.069,SEAT),color)
    for index,y in enumerate((-.028,.028)):
        mesh_box(stage,f'/Asset/entity/rail{index}',(.025,y,SEAT+.006),(.146,.010,.012),color)
    mesh_box(stage,'/Asset/entity/stop',(.103,0,(SEAT+.027)/2),(.014,.044,SEAT+.027),color)
    return entity


def install(root, *, update_demo_rack=False):
    directory = root/'objects/chemlab'
    rows = [
        (TOOL,'Mechanical demonstration pipette',tool,.095,{
            'aliases':['移液枪','移液器','pipette'], 'initial_xy_m':[-.035,-.235],
            'grasp':{'profile':'topdown_box','axis':0,'offset_m':[0,0,.002],
                     'yaw_offsets_deg':[0.]},
            'parts':{'plunger':{'kind':'prismatic_button','prim':'plunger','joint':'PlungerJoint',
                               'axis':[1,0,0],'face_m':[-.006,0,0],'travel_m':TRAVEL}},
        }),
        (RACK,'Pipette rack',rack,None,{
            'aliases':['支架','托架','移液枪架','pipette rack','pipette fixture'], 'initial_xy_m':[-.105,-.150],
            'placement_slot':{'origin_m':[0,0,SEAT+.018]},
        }),
    ]
    if update_demo_rack:
        rows=rows[1:]
    for asset_id, label, author, mass, metadata in rows:
        folder = directory/asset_id
        if folder.exists() and not update_demo_rack:
            raise FileExistsError(f'Registration already exists: {folder}')
        if not directory.is_dir():
            raise FileNotFoundError('Expected the ChemLab asset directory')
        if update_demo_rack and 'Original procedural mechanical simulation asset' not in (folder/'description.py').read_text():
            raise ValueError('Refusing to revise an asset from a different source')
    with TemporaryDirectory(prefix='.composition-',dir=root) as temporary:
        staging=Path(temporary)
        for asset_id, label, author, mass, metadata in rows:
            folder = staging/'objects/chemlab'/asset_id
            folder.mkdir(parents=True)
            stage = stage_at(folder/'Aligned.usda','/Asset')
            entity = author(stage)
            register(staging,asset_id,label,stage,bounds(stage,entity),mass=mass)
            (folder/'description.py').write_text(repr({'name':label,'semantic_name':metadata['aliases'],
                'unit':'m','description':f'{label}. Original procedural mechanical simulation asset.'})+'\n',encoding='utf-8')
            write(folder/'composition.json',{'asset_id':asset_id,
                  'usd':f'objects/chemlab/{asset_id}/Aligned.usda',**metadata})
        for asset_id,*_ in rows:
            source=staging/'objects/chemlab'/asset_id
            target=directory/asset_id
            if update_demo_rack:
                revisions=root/'composition-asset-revisions'
                revisions.mkdir(exist_ok=True)
                from time import time_ns
                previous=revisions/(asset_id+'-'+str(time_ns()))
                target.rename(previous)
                try:
                    source.rename(target)
                except OSError:
                    previous.rename(target)
                    raise
            else:
                source.rename(target)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',required=True,type=Path)
    parser.add_argument('--update-demo-rack',action='store_true')
    arguments=parser.parse_args()
    install(arguments.assets,update_demo_rack=arguments.update_demo_rack)
